use std::path::{Path, PathBuf};

use cogy_inference::model::{Model, Options};
use cogy_inference::pack::{Bits, pack};
use cogy_inference::weights::Weights;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn open(context: usize, expert_memory: Option<usize>, experts: Option<PathBuf>) -> anyhow::Result<Model> {
    Model::open(folder(), &Options { context, expert_memory, experts, ..Options::default() })
}

fn expected() -> (Vec<u32>, Vec<f32>) {
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    let entry = file.entry("tokens").unwrap();
    let tokens = file.bytes(entry).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    (tokens, file.floats("logits").unwrap())
}

fn furthest(found: &[f32], wanted: &[f32]) -> f32 {
    assert_eq!(found.len(), wanted.len());
    assert!(found.iter().all(|v| v.is_finite()));
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn check(name: &str, found: &[f32], wanted: &[f32]) {
    let gap = furthest(found, wanted);
    println!("{name}: furthest logit is {gap} away");
    assert!(gap < 1e-3, "{name}: a logit is {gap} away from the reference");
}

#[test]
fn whole_prompt_matches() {
    let (tokens, wanted) = expected();
    let mut model = open(300, None, None).unwrap();
    check("whole", &model.feed_scored(&tokens).unwrap(), &wanted);
}

#[test]
fn token_by_token_matches() {
    let (tokens, wanted) = expected();
    let mut model = open(300, None, None).unwrap();
    let mut found = model.feed_scored(&tokens[..13]).unwrap();
    for token in &tokens[13..] {
        found.extend(model.feed(&[*token]).unwrap());
    }
    check("stepped", &found, &wanted);
}

#[test]
fn reset_forgets_everything() {
    let (tokens, wanted) = expected();
    let mut model = open(300, None, None).unwrap();
    model.feed(&tokens[5..40]).unwrap();
    model.reset();
    check("after reset", &model.feed_scored(&tokens).unwrap(), &wanted);
}

#[test]
fn every_expert_pick_is_counted() {
    let (tokens, _) = expected();
    let mut model = open(300, None, None).unwrap();
    for chunk in tokens.chunks(20) {
        model.feed(chunk).unwrap();
    }
    for layer in 0..model.config.linear_layers.len() {
        assert_eq!(model.expert_usage(layer).iter().sum::<u64>() as usize, tokens.len() * model.config.picks);
    }
}

#[test]
fn a_full_context_is_refused() {
    let (tokens, _) = expected();
    let mut model = open(16, None, None).unwrap();
    assert!(model.feed(&tokens).unwrap_err().to_string().contains("full"));
}

#[test]
fn paged_experts_match() {
    let (tokens, wanted) = expected();
    let each = Weights::open(folder()).map(|w| {
        ["gate_proj", "up_proj", "down_proj"].iter().flat_map(|u| ["weight", "scales", "biases"].map(|p| (u, p)))
            .map(|(u, p)| w.entry(&format!("language_model.model.layers.0.mlp.switch_mlp.{u}.{p}")).unwrap().bytes / 8)
            .sum::<usize>()
    }).unwrap();
    for slots in [8, 11, 32] {
        let mut model = open(300, Some(slots * each), None).unwrap();
        let mut found = model.feed_scored(&tokens[..270]).unwrap();
        for token in &tokens[270..] {
            found.extend(model.feed(&[*token]).unwrap());
        }
        check(&format!("{slots} slots"), &found, &wanted);
        let traffic = model.traffic().unwrap();
        println!("{slots} slots: {traffic:?}");
        assert!(if slots == 32 { traffic.read + traffic.streamed <= 32 } else { traffic.read + traffic.streamed > 32 });
    }
    assert!(open(300, Some(7 * each), None).err().unwrap().to_string().contains("at least"));
}

fn average(found: &[f32], wanted: &[f32]) -> f32 {
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).sum::<f32>() / wanted.len() as f32
}

#[test]
fn packed_experts_run_mapped_and_paged() {
    let (tokens, wanted) = expected();
    let gaps = [2, 3].map(|bits| {
        let file = std::env::temp_dir().join(format!("cogy-inference-{}-{bits}.safetensors", std::process::id()));
        pack(folder(), None, &file, Bits { experts: bits, others: Some(bits) }, |_, _| {}).unwrap();
        assert!(pack(folder(), None, &file, Bits { experts: bits, others: Some(bits) }, |_, _| {}).is_err());
        let mapped = open(300, None, Some(file.clone())).unwrap().feed_scored(&tokens).unwrap();
        let paged = open(300, Some(12 * 64 * 64), Some(file.clone())).unwrap().feed_scored(&tokens).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(furthest(&mapped, &paged) < 1e-5);
        average(&mapped, &wanted)
    });
    println!("average gap at 2 and 3 bits: {gaps:?}");
    assert!(gaps[1] > 1e-4 && gaps[1] < gaps[0] * 0.75, "{gaps:?}");
}

#[test]
fn a_prepared_pool_reads_less_and_answers_the_same() {
    let (tokens, wanted) = expected();
    let budget = Some(20 * 64 * 64);
    let mut first = open(300, budget, None).unwrap();
    let write = |model: &mut Model| {
        let mut found = model.feed_scored(&tokens[..200]).unwrap();
        for token in &tokens[200..] {
            found.extend(model.feed(&[*token]).unwrap());
        }
        check("prepared or not", &found, &wanted);
        model.traffic().unwrap().read
    };
    let unprepared = write(&mut first);
    let mut second = open(300, budget, None).unwrap();
    assert!(second.prepare(first.usage()).unwrap() > 0);
    let prepared = write(&mut second);
    println!("read while writing: {unprepared} unprepared, {prepared} prepared");
    assert!(prepared < unprepared);
    assert!(second.prepare(&[1, 2]).is_err());
}

#[test]
fn packing_the_original_loses_less() {
    let original = folder().join("original");
    let truth = Weights::open(&original).unwrap();
    let wanted = truth.floats("model.language_model.layers.0.linear_attn.out_proj.weight").unwrap();
    let gaps = [None, Some(original.as_path())].map(|from| {
        let file = std::env::temp_dir().join(format!("cogy-original-{}-{}.safetensors", std::process::id(), from.is_some()));
        pack(folder(), from, &file, Bits { experts: 3, others: Some(3) }, |_, _| {}).unwrap();
        let packed = Weights::open_file(&file).unwrap();
        for name in ["language_model.model.layers.1.linear_attn.conv1d.weight", "language_model.model.layers.2.mlp.gate.weight",
            "language_model.model.embed_tokens.scales"] {
            assert_eq!(packed.has(name), from.is_some(), "{name}");
        }
        let rows = cogy_inference::weights::Rows::open(&packed, "language_model.model.layers.0.linear_attn.out_proj", 128).unwrap();
        let mut row = vec![0.0; 128];
        let lost: f32 = (0..64).map(|i| {
            rows.read(&packed, i, 1.0, &mut row);
            row.iter().zip(&wanted[i * 128..]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
        }).sum();
        let mut model = open(300, None, Some(file.clone())).unwrap();
        assert!(model.feed(&[1, 2, 3]).unwrap().iter().all(|v| v.is_finite()));
        std::fs::remove_file(file).unwrap();
        lost
    });
    println!("lost: {gaps:?}");
    assert!(gaps[1] < gaps[0], "{gaps:?}");
}
