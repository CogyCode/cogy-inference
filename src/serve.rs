use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::sse::{Event as Line, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio_stream::{StreamExt, wrappers::UnboundedReceiverStream};

use crate::answer::Part;
use crate::generate::{Event, Job, Worker};
use crate::model::Steps;
use crate::profile;
use crate::sample::Sampling;
use crate::tools::{self, ToolCall};

const LARGEST_BODY: usize = 64 << 20;
const MOST_STOPS: usize = 64;

pub struct Service {
    pub name: String,
    pub worker: Worker,
    pub local: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<u64>,
    stop: Option<Stop>,
    reasoning_effort: Option<String>,
    expert_profile: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Map<String, Value>,
}

struct Refusal(StatusCode, String);

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let kind = if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": kind}}))).into_response()
    }
}

fn refuse(message: impl Into<String>) -> Refusal {
    Refusal(StatusCode::BAD_REQUEST, message.into())
}

fn broke(message: impl Into<String>) -> Refusal {
    Refusal(StatusCode::INTERNAL_SERVER_ERROR, message.into())
}

fn host(authority: &str) -> &str {
    match authority.strip_prefix('[') {
        Some(rest) => rest.split_once(']').map_or(rest, |(host, _)| host),
        None => authority.rsplit_once(':').map_or(authority, |(host, _)| host),
    }
}

fn is_local(authority: &str) -> bool {
    let host = host(authority);
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn allowed(method: &Method, headers: &HeaderMap, local: bool) -> Result<(), Refusal> {
    let forbidden = |message: &str| Err(Refusal(StatusCode::FORBIDDEN, message.into()));
    let text = |name| headers.get(name).map(|value| value.to_str().unwrap_or_default());
    if local && text(header::HOST).is_some_and(|host| !is_local(host)) {
        return forbidden("this server only answers to localhost");
    }
    let site = text(header::ORIGIN).map(|origin| origin.split_once("://").map_or("", |(_, rest)| rest));
    if site.is_some_and(|site| !is_local(site)) {
        return forbidden("web pages from other sites cannot use this server");
    }
    let kind = text(header::CONTENT_TYPE).unwrap_or_default().split(';').next().unwrap_or_default().trim();
    if method == Method::POST && !kind.eq_ignore_ascii_case("application/json") {
        return Err(Refusal(StatusCode::UNSUPPORTED_MEDIA_TYPE, "send Content-Type: application/json".into()));
    }
    Ok(())
}

async fn gate(State(service): State<Arc<Service>>, request: Request, next: Next) -> Response {
    match allowed(request.method(), request.headers(), service.local) {
        Ok(()) => next.run(request).await,
        Err(refusal) => refusal.into_response(),
    }
}

pub fn router(service: Service) -> Router {
    let service = Arc::new(service);
    Router::new()
        .route("/health", get(async || Json(json!({"status": "ok"}))))
        .route("/status", get(status))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(from_fn_with_state(service.clone(), gate))
        .with_state(service)
}

async fn status(State(service): State<Arc<Service>>) -> Json<Value> {
    let status = service.worker.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let steps = |s: Steps| json!({"steps": s.taken, "guessed": s.guessed, "accepted": s.accepted});
    Json(json!({
        "status": if status.busy { "busy" } else { "idle" },
        "version": env!("CARGO_PKG_VERSION"),
        "model": service.name,
        "context": service.worker.loaded.context,
        "conversation_tokens": status.held,
        "answered": status.answered,
        "slots": {"count": service.worker.loaded.slots, "busy": status.active, "waiting": status.waiting},
        "memory": {"used": status.memory[0], "most": status.memory[1]},
        "last": {"prompt_tokens_per_second": status.reading, "tokens_per_second": status.writing},
        "drafted": steps(status.steps[0]),
        "copied": steps(status.steps[1]),
        "neural": status.neural.map(|n| json!({"reads": n.reads, "tokens": n.tokens, "seconds": n.seconds})),
        "experts": status.traffic.map(|t| json!({"kept": t.kept, "read": t.read, "streamed": t.streamed})),
    }))
}

async fn models(State(service): State<Arc<Service>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [
        {"id": service.name, "object": "model", "owned_by": "local", "context": service.worker.loaded.context}]}))
}

fn sampling(chat: &Chat, normal: Sampling) -> Result<Sampling, Refusal> {
    let chosen = Sampling {
        temperature: chat.temperature.unwrap_or(normal.temperature),
        top_p: chat.top_p.unwrap_or(normal.top_p),
        top_k: chat.top_k.unwrap_or(normal.top_k),
        seed: chat.seed,
    };
    if !(0.0..=2.0).contains(&chosen.temperature) {
        return Err(refuse("temperature must be 0 to 2"));
    }
    if !(chosen.top_p > 0.0 && chosen.top_p <= 1.0) {
        return Err(refuse("top_p must be above 0 and at most 1"));
    }
    Ok(chosen)
}

async fn chat(State(service): State<Arc<Service>>, request: Request) -> Result<Response, Refusal> {
    let body = axum::body::to_bytes(request.into_body(), LARGEST_BODY).await.map_err(|e| refuse(format!("the request cannot be read: {e}")))?;
    let chat: Chat = serde_json::from_slice(&body).map_err(|e| refuse(e.to_string()))?;
    if chat.model != service.name {
        return Err(Refusal(StatusCode::NOT_FOUND, format!("this server runs {}, not {}", service.name, chat.model)));
    }
    if chat.messages.is_empty() {
        return Err(refuse("messages is empty"));
    }
    if chat.max_tokens.is_some() && chat.max_completion_tokens.is_some() {
        return Err(refuse("give max_tokens or max_completion_tokens, not both"));
    }
    tools::check(&chat.tools).map_err(|e| refuse(e.to_string()))?;
    let tools = match chat.tool_choice.as_ref().map(|c| c.as_str()) {
        None | Some(Some("auto")) => chat.tools.clone(),
        Some(Some("none")) => Vec::new(),
        _ => return Err(refuse("tool_choice can be auto or none: this engine cannot force a call yet")),
    };
    if chat.parallel_tool_calls == Some(false) {
        return Err(refuse("parallel_tool_calls cannot be turned off in this engine yet"));
    }
    let longest = chat.max_completion_tokens.or(chat.max_tokens);
    if longest == Some(0) {
        return Err(refuse("the longest answer must be at least 1 token"));
    }
    let sampling = sampling(&chat, service.worker.loaded.sampling)?;
    let mut settings = chat.chat_template_kwargs;
    for taken in ["messages", "add_generation_prompt", "tools"] {
        if settings.contains_key(taken) {
            return Err(refuse(format!("chat_template_kwargs cannot set {taken}")));
        }
    }
    if let Some(effort) = chat.reasoning_effort
        && settings.insert("reasoning_effort".into(), effort.into()).is_some()
    {
        return Err(refuse("reasoning_effort is given twice"));
    }
    let stops = match chat.stop {
        None => Vec::new(),
        Some(Stop::One(stop)) => vec![stop],
        Some(Stop::Many(stops)) => stops,
    };
    if stops.len() > MOST_STOPS {
        return Err(refuse(format!("stop can hold {MOST_STOPS} sequences")));
    }
    if stops.iter().any(String::is_empty) {
        return Err(refuse("a stop sequence is empty"));
    }
    if let Some(name) = &chat.expert_profile {
        profile::check(name).map_err(|e| refuse(e.to_string()))?;
        if !service.worker.loaded.profiles {
            return Err(refuse("expert_profile needs the server to be started with --profiles"));
        }
    }
    let (events, mut answers) = unbounded_channel();
    if service.worker.is_full() {
        return Err(Refusal(StatusCode::SERVICE_UNAVAILABLE, "too many requests are waiting".into()));
    }
    service.worker.ask(Job { messages: chat.messages, tools, settings, sampling, longest, stops, profile: chat.expert_profile, events }).map_err(|e| broke(e.to_string()))?;
    let first = match answers.recv().await {
        Some(Event::Refused(message)) => return Err(refuse(message)),
        Some(Event::Failed(message)) => return Err(broke(message)),
        Some(event) => event,
        None => return Err(broke("the model stopped before answering")),
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let head = Head { id: format!("chatcmpl-{:x}", now.as_nanos()), created: now.as_secs(), model: service.name.clone() };
    if chat.stream {
        Ok(stream(head, first, answers, chat.stream_options.is_some_and(|o| o.include_usage)))
    } else {
        whole(head, first, answers).await.map(IntoResponse::into_response)
    }
}

struct Head {
    id: String,
    created: u64,
    model: String,
}

impl Head {
    fn body(&self, object: &str, choices: Value) -> Value {
        json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices})
    }

    fn call(&self, index: usize, call: &ToolCall) -> Value {
        let arguments = Value::from(call.arguments.clone()).to_string();
        json!({"index": index, "id": format!("call_{}_{index}", self.id), "type": "function",
               "function": {"name": call.name, "arguments": arguments}})
    }

    fn piece(&self, delta: Value, reason: Option<&str>) -> Line {
        Line::default().data(self.body("chat.completion.chunk", json!([{"index": 0, "delta": delta, "finish_reason": reason}])).to_string())
    }
}

fn usage(prompt: usize, cached: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
           "prompt_tokens_details": {"cached_tokens": cached}})
}

struct Timings {
    read: usize,
    cached: usize,
    written: usize,
    reading: f64,
    writing: f64,
    guessed: usize,
    accepted: usize,
}

impl Timings {
    fn body(&self) -> Value {
        let each = |count: usize, seconds: f64| if count > 0 { seconds * 1e3 / count as f64 } else { 0.0 };
        let rate = |count: usize, seconds: f64| if seconds > 0.0 { count as f64 / seconds } else { 0.0 };
        json!({"cache_n": self.cached, "prompt_n": self.read, "prompt_ms": self.reading * 1e3,
               "prompt_per_token_ms": each(self.read, self.reading), "prompt_per_second": rate(self.read, self.reading),
               "predicted_n": self.written, "predicted_ms": self.writing * 1e3,
               "predicted_per_token_ms": each(self.written, self.writing), "predicted_per_second": rate(self.written, self.writing),
               "draft_n": self.guessed, "draft_n_accepted": self.accepted})
    }
}

async fn whole(head: Head, first: Event, mut answers: UnboundedReceiver<Event>) -> Result<Json<Value>, Refusal> {
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut next = Some(first);
    while let Some(event) = next {
        match event {
            Event::Part(Part::Reasoning(piece)) => reasoning.push_str(&piece),
            Event::Part(Part::Content(piece)) => content.push_str(&piece),
            Event::Part(Part::Tool(call)) => calls.push(head.call(calls.len(), &call)),
            Event::Refused(message) => return Err(refuse(message)),
            Event::Failed(message) => return Err(broke(message)),
            Event::Done { reason, prompt, cached, completion, reading, writing, guessed, accepted } => {
                let timings = Timings { read: prompt - cached, cached, written: completion, reading, writing, guessed, accepted }.body();
                let mut message = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = reasoning.into();
                }
                if !calls.is_empty() {
                    message["tool_calls"] = calls.into();
                    if message["content"] == "" {
                        message["content"] = Value::Null;
                    }
                }
                let mut body = head.body("chat.completion", json!([{"index": 0, "message": message, "finish_reason": reason}]));
                body["usage"] = usage(prompt, cached, completion);
                body["timings"] = timings;
                return Ok(Json(body));
            }
        }
        next = answers.recv().await;
    }
    Err(broke("the model stopped before finishing"))
}

fn stream(head: Head, first: Event, answers: UnboundedReceiver<Event>, counted: bool) -> Response {
    let mut calls = 0;
    let opening = head.piece(json!({"role": "assistant", "content": ""}), None);
    let lines = tokio_stream::once(first).chain(UnboundedReceiverStream::new(answers)).map(move |event| match event {
        Event::Part(Part::Reasoning(piece)) => vec![head.piece(json!({"reasoning_content": piece}), None)],
        Event::Part(Part::Content(piece)) => vec![head.piece(json!({"content": piece}), None)],
        Event::Part(Part::Tool(call)) => {
            calls += 1;
            vec![head.piece(json!({"tool_calls": [head.call(calls - 1, &call)]}), None)]
        }
        Event::Refused(message) | Event::Failed(message) => {
            vec![Line::default().data(json!({"error": {"message": message, "type": "server_error"}}).to_string())]
        }
        Event::Done { reason, prompt, cached, completion, reading, writing, guessed, accepted } => {
            let timings = Timings { read: prompt - cached, cached, written: completion, reading, writing, guessed, accepted }.body();
            let mut last = head.body("chat.completion.chunk", json!([{"index": 0, "delta": {}, "finish_reason": reason}]));
            last["timings"] = timings;
            let mut lines = vec![Line::default().data(last.to_string())];
            if counted {
                let mut body = head.body("chat.completion.chunk", json!([]));
                body["usage"] = usage(prompt, cached, completion);
                lines.push(Line::default().data(body.to_string()));
            }
            lines.push(Line::default().data("[DONE]"));
            lines
        }
    });
    let lines = tokio_stream::once(vec![opening]).chain(lines);
    Sse::new(flatten(lines)).into_response()
}

fn flatten(lines: impl tokio_stream::Stream<Item = Vec<Line>> + Send + 'static) -> impl tokio_stream::Stream<Item = Result<Line, Infallible>> {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        tokio::pin!(lines);
        while let Some(group) = lines.next().await {
            for line in group {
                if sender.send(Ok(line)).await.is_err() {
                    return;
                }
            }
        }
    });
    tokio_stream::wrappers::ReceiverStream::new(receiver)
}
