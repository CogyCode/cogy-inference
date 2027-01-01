use std::path::Path;

use cogy_inference::image::Picture;
use cogy_inference::model::{Model, Options};
use cogy_inference::weights::Weights;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn furthest(found: &[f32], wanted: &[f32]) -> f32 {
    assert_eq!(found.len(), wanted.len());
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn a_picture_matches_the_reference() {
    let file = Weights::open_file(&folder().join("expected_image.safetensors")).unwrap();
    let tokens: Vec<u32> = file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let wanted = file.floats("logits").unwrap();
    let mut model = Model::open(folder(), &Options { context: 200, ..Options::default() }).unwrap();
    let picture = Picture { patches: file.floats("patches").unwrap(), rows: 6, columns: 4, key: 77 };
    let keys = model.picture_tokens(&picture).unwrap();
    assert_eq!(keys.len(), 6);
    let prompt = [&tokens[..21], &keys, &tokens[27..]].concat();
    let whole = model.feed_scored(&prompt).unwrap();
    println!("furthest {}", furthest(&whole, &wanted));
    assert!(furthest(&whole, &wanted) < 1e-3);
    model.reset();
    let mut stepped = Vec::new();
    for chunk in prompt.chunks(5) {
        stepped.extend(model.feed_scored(chunk).unwrap());
    }
    assert!(furthest(&stepped, &wanted) < 1e-3);
    let other = Picture { key: 78, patches: picture.patches.iter().map(|v| -v).collect(), ..picture };
    let others = model.picture_tokens(&other).unwrap();
    assert!(keys.iter().all(|key| !others.contains(key)));
    assert_eq!(model.resume(&[&tokens[..21], &others, &tokens[27..]].concat()).unwrap(), 0);
}
