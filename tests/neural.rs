use std::path::{Path, PathBuf};

use cogy_inference::model::{Model, Options};
use cogy_inference::neural::build;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn longer() -> PathBuf {
    let out = std::env::temp_dir().join(format!("cogy-neural-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
    for name in ["model.safetensors", "generation_config.json", "tokenizer.json", "chat_template.jinja"] {
        std::fs::copy(folder().join(name), out.join(name)).unwrap();
    }
    let config = std::fs::read_to_string(folder().join("config.json")).unwrap();
    let wider = config.replace("\"max_position_embeddings\": 4096", "\"max_position_embeddings\": 16384");
    assert_ne!(config, wider);
    std::fs::write(out.join("config.json"), wider).unwrap();
    out
}

#[test]
fn reading_on_the_neural_engine_matches_the_gpu() {
    let model = longer();
    let files = model.join("neural");
    build(&model, &files, |_, _| ()).unwrap();
    let tokens: Vec<u32> = (0..11000u32).map(|i| (i * 7 + i / 11) % 100 + 1).collect();
    let open = |neural| Model::open(&model, &Options { context: 11100, neural, ..Options::default() }).unwrap();
    let (mut plain, mut both) = (open(None), open(Some(files.clone())));
    let mut gaps = Vec::new();
    for part in [&tokens[..3072], &tokens[3072..10240]].into_iter().chain(tokens[10240..10440].chunks(1)) {
        let (wanted, found) = (plain.feed(part).unwrap(), both.feed(part).unwrap());
        gaps.push(wanted.iter().zip(&found).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
        assert_eq!(plain.tokens(), both.tokens());
    }
    assert!(gaps[..2].iter().all(|gap| *gap < 0.05), "{:?}", &gaps[..2]);
    assert!(plain.neural().is_none());
    assert_eq!(both.neural().map(|n| (n.reads, n.tokens)), Some((2, 10240)));
    gaps.sort_by(f32::total_cmp);
    assert!(gaps[gaps.len() / 2] < 0.005, "{}", gaps[gaps.len() / 2]);
    std::fs::remove_dir_all(model).unwrap();
}

#[test]
fn missing_files_are_refused() {
    let missing = std::env::temp_dir().join("cogy-neural-none");
    let error = Model::open(folder(), &Options { context: 4096, neural: Some(missing), ..Options::default() }).err().unwrap();
    assert!(error.to_string().contains("is missing"), "{error}");
}
