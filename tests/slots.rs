use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use cogy_inference::generate::Worker;
use cogy_inference::model::{Model, Options, Sessions};
use cogy_inference::serve::{Service, router};
use cogy_inference::weights::Weights;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn expected() -> (Vec<u32>, Vec<f32>) {
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    let tokens = file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    (tokens, file.floats("logits").unwrap())
}

fn service(slots: usize) -> Arc<Router> {
    let worker = Worker::start(PathBuf::from(folder()), Options { context: 400, slots, ..Options::default() }).unwrap();
    Arc::new(router(Service { name: "tiny".into(), worker, local: true }))
}

async fn ask(service: Arc<Router>, words: String, longest: usize) -> Value {
    let body = json!({"model": "tiny", "messages": [{"role": "user", "content": words}], "temperature": 0, "max_tokens": longest});
    let request = Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let response = (*service).clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body: Value = serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    body
}

async fn status(service: &Arc<Router>) -> Value {
    let response = (**service).clone().oneshot(Request::get("/status").body(Body::empty()).unwrap()).await.unwrap();
    serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

#[test]
fn conversations_in_turns_match_conversations_alone() {
    let (tokens, wanted) = expected();
    let mut model = Model::open(folder(), &Options { context: 400, slots: 3, ..Options::default() }).unwrap();
    let other: Vec<u32> = (0..240).map(|i| (i * 7) % 120).collect();
    let mut alone = Vec::new();
    for part in other.chunks(40) {
        alone = model.feed(part).unwrap();
    }
    model.reset();
    let mut mixed = Vec::new();
    for at in (0..240).step_by(40) {
        model.sit(0).unwrap();
        let found = model.feed(&tokens[at..at + 40]).unwrap();
        let gap = found.iter().zip(&wanted[(at + 39) * 128..(at + 40) * 128]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(gap < 1e-3, "{gap}");
        model.sit(2).unwrap();
        mixed = model.feed(&other[at..at + 40]).unwrap();
    }
    assert_eq!(alone, mixed);
    assert_eq!([0, 1, 2].map(|seat| model.length(seat)), [240, 0, 240]);
    assert!(!model.is_open(1));
}

#[test]
fn a_seat_given_up_is_kept_on_the_shelf() {
    let (tokens, wanted) = expected();
    let shelf = std::env::temp_dir().join(format!("cogy-seats-{}", std::process::id()));
    let options = Options { context: 400, slots: 2, sessions: Some(Sessions { folder: shelf.clone(), space: 50_000_000 }), ..Options::default() };
    let mut model = Model::open(folder(), &options).unwrap();
    model.feed(&tokens[..280]).unwrap();
    model.mark();
    model.sit(1).unwrap();
    let before = model.length(0);
    model.leave(0).unwrap();
    assert_eq!((before, model.length(0), model.is_open(0)), (280, 0, false));
    assert_eq!(model.resume(&tokens[..290]).unwrap(), 280);
    let found = model.feed(&tokens[280..290]).unwrap();
    let gap = found.iter().zip(&wanted[289 * 128..290 * 128]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(gap < 1e-3, "{gap}");
    std::fs::remove_dir_all(shelf).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn answers_side_by_side_match_answers_alone() {
    let words: Vec<String> = (0..7).map(|i| format!("hello {} number {i}", "and again ".repeat(i * 3))).collect();
    let alone = service(1);
    let mut wanted = Vec::new();
    for text in &words {
        wanted.push(ask(alone.clone(), text.clone(), 60).await["choices"][0].clone());
    }
    for slots in [2, 4] {
        let together = service(slots);
        let asked: Vec<_> = words.iter().map(|text| tokio::spawn(ask(together.clone(), text.clone(), 60))).collect();
        for (asked, wanted) in asked.into_iter().zip(&wanted) {
            assert_eq!(&asked.await.unwrap()["choices"][0], wanted);
        }
        let said = status(&together).await;
        assert_eq!(said["slots"], json!({"count": slots, "busy": 0, "waiting": 0}));
        assert_eq!((&said["status"], &said["answered"]), (&json!("idle"), &json!(7)));
    }
}

#[test]
fn impossible_slots_are_refused() {
    for slots in [0, 17] {
        let error = Model::open(folder(), &Options { context: 400, slots, ..Options::default() }).err().unwrap();
        assert!(error.to_string().contains("slots must be 1 to 16"), "{error}");
    }
}
