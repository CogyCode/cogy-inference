use std::path::{Path, PathBuf};

use cogy_inference::convert::convert;
use cogy_inference::image::Picture;
use cogy_inference::model::{Model, Options};
use cogy_inference::pack::Bits;
use cogy_inference::text::Text;
use cogy_inference::weights::Weights;

fn original() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny/original"))
}

fn made(bits: usize) -> PathBuf {
    let out = std::env::temp_dir().join(format!("cogy-official-{}-{bits}", std::process::id()));
    convert(original(), &out, Bits { experts: bits, others: Some(bits) }, |_, _| {}).unwrap();
    assert!(convert(original(), &out, Bits { experts: bits, others: Some(bits) }, |_, _| {}).is_err());
    out
}

#[test]
fn the_official_model_converts_and_matches_full_precision() {
    let file = Weights::open_file(&original().join("expected.safetensors")).unwrap();
    let tokens: Vec<u32> = file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let wanted = file.floats("logits").unwrap();
    let gaps = [8, 4, 2].map(|bits| {
        let folder = made(bits);
        let mut model = Model::open(&folder, &Options { context: 200, ..Options::default() }).unwrap();
        assert_eq!(model.config.stops, [126, 127]);
        let found = model.feed_scored(&tokens).unwrap();
        let picture = Picture { patches: vec![0.1; 24 * 96], rows: 6, columns: 4, key: 1 };
        assert_eq!(model.picture_tokens(&picture).unwrap().len(), 6);
        Text::open(&folder).unwrap();
        std::fs::remove_dir_all(folder).unwrap();
        found.iter().zip(&wanted).map(|(a, b)| (a - b).abs()).sum::<f32>() / wanted.len() as f32
    });
    println!("average gap to full precision at 8, 4 and 2 bits: {gaps:?}");
    assert!(gaps[0] < gaps[1] && gaps[1] < gaps[2], "{gaps:?}");
    assert!(gaps[0] < gaps[1] / 2.0, "{gaps:?}");
}
