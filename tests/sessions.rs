use std::path::Path;

use cogy_inference::model::{Model, Options, Sessions};
use cogy_inference::weights::Weights;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn expected() -> (Vec<u32>, Vec<f32>) {
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    let tokens = file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    (tokens, file.floats("logits").unwrap())
}

fn check(model: &mut Model, prompt: &[u32], wanted: &[f32], cached: usize) {
    assert_eq!(model.resume(prompt).unwrap(), cached);
    let found = model.feed(&prompt[cached..]).unwrap();
    let wanted = &wanted[(prompt.len() - 1) * 128..prompt.len() * 128];
    let gap = found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(gap < 1e-3, "{gap}");
    model.mark();
}

#[test]
fn an_edited_conversation_goes_back_to_its_last_mark() {
    let (tokens, wanted) = expected();
    let mut model = Model::open(folder(), &Options { context: 400, ..Options::default() }).unwrap();
    check(&mut model, &tokens[..100], &wanted, 0);
    model.feed(&[5, 6, 7, 8, 9]).unwrap();
    check(&mut model, &tokens[..170], &wanted, 100);
    check(&mut model, &tokens[..171], &wanted, 170);
    model.feed(&[5; 60]).unwrap();
    check(&mut model, &tokens[..140], &wanted, 100);
}

#[test]
fn a_stored_conversation_comes_back_exact() {
    let (tokens, wanted) = expected();
    let shelf = std::env::temp_dir().join(format!("cogy-sessions-{}", std::process::id()));
    let options = Options { context: 400, sessions: Some(Sessions { folder: shelf.clone(), space: 50_000_000 }), ..Options::default() };
    let mut model = Model::open(folder(), &options).unwrap();
    check(&mut model, &tokens[..280], &wanted, 0);
    let other: Vec<u32> = (0..290).map(|i| (i * 7) % 120).collect();
    assert_eq!(model.resume(&other).unwrap(), 0);
    model.feed(&other).unwrap();
    model.mark();
    check(&mut model, &tokens, &wanted, 280);
    model.store().unwrap();
    drop(model);
    let mut again = Model::open(folder(), &options).unwrap();
    assert_eq!(again.resume(&[&other[..], &[3]].concat()).unwrap(), 290);
    std::fs::remove_dir_all(shelf).unwrap();
}

#[test]
fn a_stopped_conversation_can_be_asked_again() {
    let (tokens, wanted) = expected();
    let shelf = std::env::temp_dir().join(format!("cogy-stopped-{}", std::process::id()));
    let options = Options { context: 400, sessions: Some(Sessions { folder: shelf.clone(), space: 50_000_000 }), ..Options::default() };
    let mut model = Model::open(folder(), &options).unwrap();
    check(&mut model, &tokens[..270], &wanted, 0);
    check(&mut model, &tokens[..290], &wanted, 270);
    model.feed(&[5, 6, 7]).unwrap();
    model.store().unwrap();
    model.store().unwrap();
    drop(model);
    assert_eq!(std::fs::read_dir(&shelf).unwrap().count(), 1);
    use std::os::unix::fs::PermissionsExt;
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&shelf), 0o700);
    for file in std::fs::read_dir(&shelf).unwrap() {
        assert_eq!(mode(&file.unwrap().path()), 0o600);
    }
    let mut again = Model::open(folder(), &options).unwrap();
    check(&mut again, &tokens[..290], &wanted, 270);
    std::fs::remove_dir_all(shelf).unwrap();
}

fn far(found: &[f32], wanted: &[f32]) -> f32 {
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn a_long_conversation_goes_back_and_comes_back_exact() {
    let base = std::env::temp_dir().join(format!("cogy-long-{}", std::process::id()));
    std::fs::create_dir_all(&base).unwrap();
    for name in ["model.safetensors", "generation_config.json", "tokenizer.json", "chat_template.jinja"] {
        std::fs::copy(folder().join(name), base.join(name)).unwrap();
    }
    let config = std::fs::read_to_string(folder().join("config.json")).unwrap();
    std::fs::write(base.join("config.json"), config.replace("\"max_position_embeddings\": 4096", "\"max_position_embeddings\": 65536")).unwrap();
    let options = Options { context: 65536, sessions: Some(Sessions { folder: base.join("shelf"), space: 2_000_000_000 }), ..Options::default() };
    let tokens: Vec<u32> = (0..50003u32).map(|i| (i * 7 + i / 11 + i * i % 13) % 100 + 1).collect();
    let mut model = Model::open(&base, &options).unwrap();
    model.feed(&tokens[..16381]).unwrap();
    model.mark();
    model.feed(&tokens[16381..40000]).unwrap();
    let wanted = model.feed(&tokens[40000..40007]).unwrap();
    assert!(model.room() >= 40007);
    assert_eq!(model.resume(&tokens[..16390]).unwrap(), 16381);
    model.feed(&tokens[16381..40000]).unwrap();
    assert!(far(&model.feed(&tokens[40000..40007]).unwrap(), &wanted) < 1e-3);
    model.mark();
    let wanted = model.feed(&tokens[40007..]).unwrap();
    model.leave(0).unwrap();
    assert_eq!((model.length(0), model.room()), (0, 32768));
    assert_eq!(model.resume(&tokens).unwrap(), 40007);
    assert!(far(&model.feed(&tokens[40007..]).unwrap(), &wanted) < 1e-3);
    std::fs::remove_dir_all(base).unwrap();
}
