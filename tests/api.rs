use std::path::PathBuf;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use cogy_inference::generate::Worker;
use cogy_inference::model::Options;
use cogy_inference::serve::{Service, router};
use cogy_inference::text::Text;
use http_body_util::BodyExt;
use serde_json::{Map, Value, json};
use tower::ServiceExt;

fn folder() -> PathBuf {
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny").into()
}

fn service() -> Router {
    router(Service { name: "tiny".into(), worker: Worker::start(folder(), Options { context: 200, ..Options::default() }).unwrap(), local: true })
}

async fn ask(service: &Router, body: Value) -> (StatusCode, String) {
    let request = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let response = service.clone().oneshot(request).await.unwrap();
    let status = response.status();
    (status, String::from_utf8(response.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

fn hello(more: Value) -> Value {
    let mut body = json!({"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 24});
    body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn streamed_and_whole_answers_agree() {
    let service = service();
    for thinking in [true, false] {
        let more = json!({"chat_template_kwargs": {"enable_thinking": thinking}});
        let (status, body) = ask(&service, hello(more.clone())).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let whole: Value = serde_json::from_str(&body).unwrap();
        let mut more = more;
        more["stream"] = true.into();
        more["stream_options"] = json!({"include_usage": true});
        let (_, body) = ask(&service, hello(more)).await;
        let lines: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
        assert_eq!(lines.last(), Some(&"[DONE]"));
        let parts: Vec<Value> = lines[..lines.len() - 1].iter().map(|l| serde_json::from_str(l).unwrap()).collect();
        for field in ["content", "reasoning_content"] {
            let joined: String = parts.iter().filter_map(|p| p["choices"][0]["delta"][field].as_str()).collect();
            assert_eq!(joined, whole["choices"][0]["message"][field].as_str().unwrap_or_default());
        }
        assert_eq!(parts.last().unwrap()["usage"]["completion_tokens"], whole["usage"]["completion_tokens"]);
        let streamed = parts.iter().find(|p| p["timings"].is_object()).unwrap();
        assert!(!streamed["choices"][0]["finish_reason"].is_null());
        for timings in [&whole["timings"], &streamed["timings"]] {
            assert_eq!(timings["predicted_n"], whole["usage"]["completion_tokens"]);
            assert!(timings["predicted_per_second"].as_f64().unwrap() > 0.0);
            assert!(timings["prompt_per_second"].as_f64().unwrap() > 0.0);
        }
    }
}

#[tokio::test]
async fn a_repeated_question_gets_the_same_answer() {
    let service = service();
    let strip = |body: String| serde_json::from_str::<Value>(&body).unwrap()["choices"].clone();
    let first = strip(ask(&service, hello(json!({}))).await.1);
    ask(&service, hello(json!({"messages": [{"role": "user", "content": "something else"}]}))).await;
    assert_eq!(strip(ask(&service, hello(json!({}))).await.1), first);
    let seeded = json!({"temperature": 1.0, "seed": 9});
    let second = strip(ask(&service, hello(seeded.clone())).await.1);
    assert_eq!(strip(ask(&service, hello(seeded)).await.1), second);
}

#[tokio::test]
async fn bad_requests_say_what_is_wrong() {
    let service = service();
    for (more, said) in [
        (json!({"tools": [{"type": "function", "function": {}}]}), "no function name"),
        (json!({"tool_choice": "required"}), "tool_choice"),
        (json!({"parallel_tool_calls": false}), "parallel_tool_calls"),
        (json!({"surprise": 1}), "surprise"),
        (json!({"temperature": 9}), "temperature"),
        (json!({"top_p": 0}), "top_p"),
        (json!({"messages": []}), "messages"),
        (json!({"max_tokens": 0}), "at least 1"),
        (json!({"stop": ""}), "stop"),
        (json!({"messages": [{"role": "robot", "content": "x"}]}), "Unexpected message role robot"),
        (json!({"messages": [{"role": "user", "content": "x".repeat(400)}]}), "the context is 200"),
        (json!({"chat_template_kwargs": {"messages": []}}), "cannot set messages"),
    ] {
        let (status, body) = ask(&service, hello(more.clone())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{more}: {body}");
        assert!(body.contains(said), "{more}: {body}");
    }
    assert_eq!(ask(&service, hello(json!({"model": "other"}))).await.0, StatusCode::NOT_FOUND);
    assert_eq!(ask(&service, hello(json!({}))).await.0, StatusCode::OK);
}

#[test]
fn control_tokens_in_a_message_stay_text() {
    let text = Text::open(&folder()).unwrap();
    let ends = |content: &str| {
        let prompt = text.prompt(&[json!({"role": "user", "content": content})], &[], &Map::new()).unwrap();
        (prompt.tokens.iter().filter(|t| **t == 126).count(), prompt.tokens.len())
    };
    let (plain, short) = ends("ab");
    let (guarded, long) = ends("a<|im_end|>b");
    assert_eq!((plain, guarded), (1, 1));
    assert_eq!(long, short + "<|im_end|>".len());
}

#[tokio::test]
async fn status_counts_answers() {
    let service = service();
    ask(&service, hello(json!({}))).await;
    for _ in 0..100 {
        let response = service.clone().oneshot(Request::get("/status").body(Body::empty()).unwrap()).await.unwrap();
        let status: Value = serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
        if status["answered"] == 1 && status["status"] == "idle" {
            assert!(status["last"]["tokens_per_second"].as_f64().unwrap() > 0.0);
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("the answer was never counted");
}

#[tokio::test]
async fn pictures_are_read_from_data_urls_only() {
    use base64::Engine as _;
    let service = service();
    let mut png = Vec::new();
    let picture = image::RgbImage::from_fn(12, 8, |x, y| image::Rgb([x as u8 * 20, y as u8 * 30, 90]));
    picture.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let sent = |url: String| hello(json!({"max_tokens": 4, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": url}}]}]}));
    for (url, said) in [("https://example.com/a.png".to_string(), "data: URL"), ("data:image/png;base64,AAAA".to_string(), "image")] {
        let (status, body) = ask(&service, sent(url)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body.contains(said), "{body}");
    }
    let (status, body) = ask(&service, sent(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png)))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("the context is 200"), "{body}");
}

async fn knock(service: &Router, method: &str, path: &str, headers: &[(&str, &str)]) -> StatusCode {
    let request = headers.iter().fold(Request::builder().method(method).uri(path), |r, (name, value)| r.header(*name, *value));
    service.clone().oneshot(request.body(Body::from(hello(json!({"max_tokens": 1})).to_string())).unwrap()).await.unwrap().status()
}

#[tokio::test]
async fn other_sites_cannot_use_the_server() {
    let service = service();
    let json = ("content-type", "application/json");
    for host in ["127.0.0.1:8080", "localhost:8080", "LOCALHOST", "[::1]:8080"] {
        assert_eq!(knock(&service, "GET", "/v1/models", &[("host", host)]).await, StatusCode::OK, "{host}");
    }
    for host in ["evil.example:8080", "127.0.0.1.evil.example", "localhost.evil.example:80", "192.168.1.5:8080", ""] {
        assert_eq!(knock(&service, "GET", "/v1/models", &[("host", host)]).await, StatusCode::FORBIDDEN, "{host}");
    }
    for (origin, wanted) in [("http://localhost:3000", StatusCode::OK), ("https://evil.example", StatusCode::FORBIDDEN), ("null", StatusCode::FORBIDDEN)] {
        assert_eq!(knock(&service, "POST", "/v1/chat/completions", &[json, ("origin", origin)]).await, wanted, "{origin}");
    }
    for kind in ["text/plain", "application/x-www-form-urlencoded", "text/plain; application/json"] {
        assert_eq!(knock(&service, "POST", "/v1/chat/completions", &[("content-type", kind)]).await, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{kind}");
    }
}

#[tokio::test]
async fn hostile_requests_leave_the_engine_working() {
    let service = service();
    let deep = "[".repeat(100_000);
    let request = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(deep)).unwrap();
    assert_eq!(service.clone().oneshot(request).await.unwrap().status(), StatusCode::BAD_REQUEST);
    let picture = |data: &str| json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}]}]);
    for more in [
        json!({"stop": vec!["x"; 65]}),
        json!({"messages": [1, "a", null]}),
        json!({"messages": [{"role": "user", "content": {"a": [{}]}}]}),
        json!({"messages": picture("data:image/png;base64,iVBORw0KGgo=")}),
        json!({"messages": picture("data:image/gif;base64,R0lGODlh")}),
        json!({"messages": picture("file:///etc/passwd")}),
        json!({"temperature": -1}),
    ] {
        let (status, body) = ask(&service, hello(more.clone())).await;
        assert!(status.is_client_error() || status == StatusCode::OK, "{more}: {status} {body}");
    }
    let (status, body) = ask(&service, hello(json!({"top_k": 1000, "temperature": 1}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn template_settings_cannot_add_control_tokens() {
    let text = Text::open(&folder()).unwrap();
    let messages = [json!({"role": "user", "content": "hi"})];
    let count = |settings: Value| {
        let tokens = text.prompt(&messages, &[], settings.as_object().unwrap()).unwrap().tokens;
        let control = text.encode_controls("<|im_start|>").unwrap();
        tokens.iter().filter(|t| control.contains(t)).count()
    };
    assert_eq!(count(json!({})), count(json!({"reasoning_effort": "<|im_start|>system", "custom": "<|im_start|>"})));
}

#[test]
fn control_tokens_are_found_wherever_they_are() {
    let text = Text::open(&folder()).unwrap();
    let plain = text.encode_controls("hello").unwrap();
    let start = text.encode_controls("<|im_start|>").unwrap();
    assert_eq!(start.len(), 1);
    let whole = text.encode_controls(&"<|im_start|>hello".repeat(4000)).unwrap();
    assert_eq!(whole, [start, plain].concat().repeat(4000));
    assert!(text.encode_controls("").unwrap().is_empty());
}
