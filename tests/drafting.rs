use std::path::{Path, PathBuf};

use cogy_inference::generate::next;
use cogy_inference::model::{Model, Options};
use cogy_inference::sample::{Sampler, Sampling};
use cogy_inference::weights::Weights;
use serde_json::{Map, Value, json};

const BLOCK: usize = 8;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

fn random_draft(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("cogy-draft-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let config = json!({"architectures": ["DFlash2DraftModel"], "hidden_size": 64, "vocab_size": 128, "intermediate_size": 96,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "sliding_window": 40, "rms_norm_eps": 1e-6,
        "num_hidden_layers": 2, "attention_bias": false, "hidden_act": "silu", "is_causal": true,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default"},
        "dflash_config": {"block_size": BLOCK, "target_layer_ids": [0, 2], "mask_token_id": 125, "attention_mode": "gqa",
            "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 32, "selector_top_k": 4,
            "output_multiplier": 1.0, "final_logit_softcapping": null}});
    std::fs::write(folder.join("config.json"), config.to_string()).unwrap();
    let mut tensors: Vec<(String, Vec<usize>)> = vec![("fc.weight".into(), vec![64, 128]), ("hidden_norm.weight".into(), vec![64]),
        ("norm.weight".into(), vec![64]), ("candidate_selector.hidden_projection.weight".into(), vec![32, 64]),
        ("candidate_selector.predecessor_codebook".into(), vec![128, 32]), ("candidate_selector.successor_codebook".into(), vec![128, 32])];
    for i in 0..2 {
        for (name, shape) in [("input_layernorm.weight", vec![64]), ("post_attention_layernorm.weight", vec![64]),
            ("self_attn.q_proj.weight", vec![128, 64]), ("self_attn.k_proj.weight", vec![64, 64]), ("self_attn.v_proj.weight", vec![64, 64]),
            ("self_attn.o_proj.weight", vec![64, 128]), ("self_attn.q_norm.weight", vec![32]), ("self_attn.k_norm.weight", vec![32]),
            ("mlp.gate_proj.weight", vec![96, 64]), ("mlp.up_proj.weight", vec![96, 64]), ("mlp.down_proj.weight", vec![64, 96]),
            ("attention_conv.base_kernel", vec![2, 2, 64]), ("attention_conv.kernel_projection.weight", vec![16, 64]),
            ("mlp_conv.base_kernel", vec![2, 2, 64]), ("mlp_conv.kernel_projection.weight", vec![16, 64])] {
            tensors.push((format!("layers.{i}.{name}"), shape));
        }
    }
    let (mut header, mut data, mut state) = (Map::new(), Vec::new(), 11u64);
    for (name, shape) in tensors {
        let start = data.len();
        for _ in 0..shape.iter().product::<usize>() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let value = ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4;
            data.extend(half::bf16::from_f32(value).to_le_bytes());
        }
        header.insert(name, json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize(text.len().next_multiple_of(8), b' ');
    let file = [&(text.len() as u64).to_le_bytes()[..], &text, &data].concat();
    std::fs::write(folder.join("model.safetensors"), file).unwrap();
    folder
}

fn open(draft: Option<PathBuf>, expert_memory: Option<usize>) -> Model {
    Model::open(folder(), &Options { context: 300, expert_memory, draft, ..Options::default() }).unwrap()
}

fn prompt() -> Vec<u32> {
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn furthest(found: &[f32], wanted: &[f32]) -> f32 {
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn undoing_guesses_leaves_the_state_exact() {
    let draft = random_draft("undo");
    let tokens = prompt();
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    let wanted = file.floats("logits").unwrap();
    let mut model = open(Some(draft.clone()), None);
    model.feed(&tokens[..40]).unwrap();
    let mut at = 40;
    for (round, (size, kept)) in [(8, 3), (8, 1), (32, 32), (8, 5), (32, 2), (17, 7), (8, 8), (32, 21), (9, 1), (8, 1), (32, 9), (8, 3)].into_iter().enumerate() {
        let mut guess = tokens[at..at + size].to_vec();
        guess[kept..].iter_mut().for_each(|t| *t = (*t + 17 + round as u32) % 120);
        let found = model.verify(&guess).unwrap();
        assert!(furthest(&found[..kept * 128], &wanted[at * 128..(at + kept) * 128]) < 1e-3, "round {round}");
        model.keep(kept).unwrap();
        at += kept;
        assert_eq!(model.tokens(), &tokens[..at]);
    }
    let rest = model.feed_scored(&tokens[at..]).unwrap();
    assert!(furthest(&rest, &wanted[at * 128..]) < 1e-3);
    std::fs::remove_dir_all(draft).unwrap();
}

#[test]
fn drafting_never_changes_the_answer() {
    let draft = random_draft("same");
    let tokens = prompt();
    for (temperature, memory) in [(0.0, None), (0.8, None), (0.0, Some(16 * 64 * 64))] {
        let write = |draft: Option<PathBuf>| {
            let mut model = open(draft, memory);
            let mut sampler = Sampler::new(Sampling { temperature, top_p: 0.9, top_k: 12, seed: Some(5) });
            let mut out = vec![sampler.pick(&model.feed(&tokens[..60]).unwrap())];
            while out.len() < 120 {
                let last = out[out.len() - 1];
                out.extend(next(&mut model, &mut sampler, last, 120).unwrap());
            }
            out.truncate(120);
            (out, model.steps())
        };
        let (plain, _) = write(None);
        let (drafted, steps) = write(Some(draft.clone()));
        println!("temperature {temperature}: {steps:?}");
        assert_eq!(plain, drafted);
    }
    std::fs::remove_dir_all(draft).unwrap();
}

#[test]
fn a_long_conversation_keeps_drafting_the_same() {
    let base = std::env::temp_dir().join(format!("cogy-long-draft-{}", std::process::id()));
    std::fs::create_dir_all(&base).unwrap();
    for name in ["model.safetensors", "generation_config.json", "tokenizer.json", "chat_template.jinja"] {
        std::fs::copy(folder().join(name), base.join(name)).unwrap();
    }
    let config = std::fs::read_to_string(folder().join("config.json")).unwrap();
    std::fs::write(base.join("config.json"), config.replace("\"max_position_embeddings\": 4096", "\"max_position_embeddings\": 65536")).unwrap();
    let draft = random_draft("long");
    let tokens: Vec<u32> = (0..30000u32).map(|i| (i * 7 + i / 11 + i * i % 13) % 100 + 1).collect();
    let open = || Model::open(&base, &Options { context: 40000, draft: Some(draft.clone()), ..Options::default() }).unwrap();
    let (mut whole, mut parts) = (open(), open());
    whole.feed(&tokens[..29000]).unwrap();
    let mut at = 0;
    for size in [700, 2048, 5, 9000, 3000, 31, 8000, 4000, 2216] {
        parts.feed(&tokens[at..at + size]).unwrap();
        at += size;
        parts.mark();
    }
    assert_eq!(at, 29000);
    let wanted = whole.propose(5).unwrap();
    assert!(!wanted.is_empty());
    let same = |found: &[(u32, f32)]| found.len() == wanted.len() && found.iter().zip(&wanted).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-2);
    let found = parts.propose(5).unwrap();
    assert!(same(&found), "{found:?} {wanted:?}");
    parts.feed(&tokens[29000..]).unwrap();
    assert_eq!(parts.resume(&[&tokens[..29000], &[3, 4][..]].concat()).unwrap(), 29000);
    let found = parts.propose(5).unwrap();
    assert!(same(&found), "{found:?} {wanted:?}");
    std::fs::remove_dir_all(draft).unwrap();
    std::fs::remove_dir_all(base).unwrap();
}
