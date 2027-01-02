use std::path::{Path, PathBuf};

use cogy_inference::config::Config;
use cogy_inference::gpu::{Buffer, Gpu};
use cogy_inference::loops::Loops;
use cogy_inference::model::{Model, Options, Sessions};
use cogy_inference::neural::build;
use cogy_inference::weights::Weights;
use serde_json::{Map, Value, json};

const HIDDEN: usize = 64;
const STREAMS: usize = 4;
const WIDE: usize = HIDDEN * STREAMS;
const RANK: usize = 32;

fn folder() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny"))
}

const BLOCK: usize = 8;

fn random_draft(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("cogy-loop-draft-{}-{name}", std::process::id()));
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

struct Made {
    folder: PathBuf,
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Made {
    fn get(&self, name: &str) -> &[f32] {
        &self.tensors.iter().find(|t| t.0 == name).unwrap().2
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

struct Numbers(u64);

impl Numbers {
    fn next(&mut self, count: usize, size: f32) -> Vec<f32> {
        (0..count).map(|_| {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * size
        }).collect()
    }
}

fn adapter(name: &str, passes: usize, neutral: bool) -> Made {
    let folder = std::env::temp_dir().join(format!("cogy-loop-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let mut numbers = Numbers(passes as u64 + 5);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let streams = vec![STREAMS, HIDDEN];
    let mut add = |name: String, shape: Vec<usize>, size: f32, base: f32| {
        let values = numbers.next(shape.iter().product(), size).into_iter().map(|v| half::bf16::from_f32(v + base).to_f32()).collect();
        tensors.push((name, shape, values));
    };
    let moved = if neutral { 0.0 } else { 0.4 };
    for side in ["s", "a"] {
        add(format!("workspace_entry.norm_{side}.weight"), streams.clone(), 0.3, 0.0);
    }
    add("workspace_entry.entry_a_t".into(), vec![2 * WIDE, RANK], 0.1, 0.0);
    add("workspace_entry.entry_b_t".into(), vec![RANK, WIDE], 0.1, 0.0);
    for layer in [2, 3] {
        add(format!("mixer.{layer}.norm.weight"), streams.clone(), 0.3, 0.0);
        add(format!("mixer.{layer}.mix_a_t"), vec![WIDE, RANK], 0.1, 0.0);
        add(format!("mixer.{layer}.mix_b_t"), vec![RANK, WIDE], 0.1, 0.0);
        for p in 1..passes {
            add(format!("pass.{p}.mixer.{layer}.one_plus_dkappa_tanh"), streams.clone(), moved, 1.0);
            add(format!("pass.{p}.mixer.{layer}.gamma_tanh"), streams.clone(), moved, 0.0);
        }
    }
    for p in 1..passes {
        add(format!("pass.{p}.workspace_entry.gs_tanh"), streams.clone(), moved, 0.0);
        add(format!("pass.{p}.workspace_entry.gm_tanh"), streams.clone(), moved, 0.0);
    }
    let (mut header, mut data) = (Map::new(), Vec::new());
    for (name, shape, values) in &tensors {
        let start = data.len();
        let low = name.ends_with("_t");
        values.iter().for_each(|v| if low { data.extend(half::bf16::from_f32(*v).to_le_bytes()) } else { data.extend(v.to_le_bytes()) });
        header.insert(name.clone(), json!({"dtype": if low { "BF16" } else { "F32" }, "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize(text.len().next_multiple_of(8), b' ');
    std::fs::write(folder.join("loop_adapter_mlx.safetensors"), [&(text.len() as u64).to_le_bytes()[..], &text, &data].concat()).unwrap();
    std::fs::write(folder.join("loop_adapter_mlx.json"), json!({"format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": passes, "core_start": 2,
        "core_end": 4, "hc_count": STREAMS, "hidden_size": HIDDEN, "mixer_layers": [2, 3], "mixer_source": "core_exit", "s_hat_mode": "rms_match",
        "delta_rms_match": true, "sushi_compat": false, "loop_cd_omega": 0.0, "has_dflash_bridges": false}).to_string()).unwrap();
    Made { folder, tensors }
}

fn options(made: &Made) -> Options {
    Options { context: 400, loops: Some(made.folder.clone()), ..Options::default() }
}

fn expected() -> (Vec<u32>, Vec<f32>) {
    let file = Weights::open_file(&folder().join("expected.safetensors")).unwrap();
    let tokens = file.bytes(file.entry("tokens").unwrap()).as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    (tokens, file.floats("logits").unwrap())
}

fn furthest(found: &[f32], wanted: &[f32]) -> f32 {
    assert_eq!(found.len(), wanted.len());
    assert!(found.iter().all(|v| v.is_finite()));
    found.iter().zip(wanted).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn size(values: &[f32]) -> f32 {
    (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32 + 1e-6).sqrt()
}

fn normed(x: &[f32], weight: &[f32]) -> Vec<f32> {
    x.chunks(HIDDEN).zip(weight.chunks(HIDDEN)).flat_map(|(x, w)| { let size = size(x); x.iter().zip(w).map(move |(x, w)| x / size * (1.0 + w)) }).collect()
}

fn times(x: &[f32], matrix: &[f32], outputs: usize) -> Vec<f32> {
    (0..outputs).map(|o| x.iter().enumerate().map(|(i, x)| x * matrix[i * outputs + o]).sum()).collect()
}

fn matched(x: &[f32], like: &[f32]) -> Vec<f32> {
    x.chunks(HIDDEN).zip(like.chunks(HIDDEN)).flat_map(|(x, like)| { let by = size(like) / size(x); x.iter().map(move |v| v * by) }).collect()
}

#[test]
fn each_step_of_the_loop_matches_its_formula() {
    let made = adapter("formula", 3, false);
    let mut gpu = Gpu::new().unwrap();
    let config = Config::open(folder()).unwrap();
    let loops = Loops::open(&made.folder, &gpu, &config).unwrap();
    for rows in [1, 7, 70] {
        let mut numbers = Numbers(rows as u64);
        let (anchor, before, state) = (numbers.next(rows * WIDE, 2.0), numbers.next(rows * WIDE, 3.0), numbers.next(rows * WIDE, 1.5));
        for turn in [1, 2] {
            let held: [Buffer; 3] = [&anchor, &before, &state].map(|values| { let b = gpu.buffer(values.len() * 4).unwrap(); b.write(values); b });
            let mut pass = gpu.pass().unwrap();
            loops.leave(&mut pass, &config, &held[0], rows).unwrap();
            loops.enter(&mut pass, &config, &held[1], turn, rows).unwrap();
            loops.blend(&mut pass, &config, &held[2], 3, turn, rows).unwrap();
            pass.finish().unwrap();
            let (mut entered, mut blended) = (Vec::new(), Vec::new());
            for ((a, s), x) in anchor.chunks(WIDE).zip(before.chunks(WIDE)).zip(state.chunks(WIDE)) {
                let carried = normed(s, made.get("workspace_entry.norm_s.weight"));
                let joined = [carried.clone(), normed(a, made.get("workspace_entry.norm_a.weight"))].concat();
                let low = times(&joined, made.get("workspace_entry.entry_a_t"), RANK);
                let change = matched(&times(&low, made.get("workspace_entry.entry_b_t"), WIDE), a);
                let (gate, gain) = (made.get(&format!("pass.{turn}.workspace_entry.gs_tanh")), made.get(&format!("pass.{turn}.workspace_entry.gm_tanh")));
                let carried = matched(&carried, a);
                entered.extend((0..WIDE).map(|i| a[i] + gate[i] * (carried[i] - a[i]) + gain[i] * change[i]));
                let low = times(&normed(s, made.get("mixer.3.norm.weight")), made.get("mixer.3.mix_a_t"), RANK);
                let change = matched(&times(&low, made.get("mixer.3.mix_b_t"), WIDE), x);
                let (keep, gain) = (made.get(&format!("pass.{turn}.mixer.3.one_plus_dkappa_tanh")), made.get(&format!("pass.{turn}.mixer.3.gamma_tanh")));
                blended.extend((0..WIDE).map(|i| keep[i] * x[i] + gain[i] * change[i]));
            }
            let gaps = [furthest(held[1].floats(rows * WIDE), &entered), furthest(held[2].floats(rows * WIDE), &blended)];
            assert!(gaps.iter().all(|gap| *gap < 2e-4), "{rows} rows, pass {turn}: {gaps:?}");
        }
    }
}

#[test]
fn a_neutral_loop_gives_the_plain_answer() {
    let (tokens, wanted) = expected();
    for passes in [2, 3] {
        let made = adapter(&format!("neutral{passes}"), passes, true);
        let mut model = Model::open(folder(), &options(&made)).unwrap();
        assert!(furthest(&model.feed_scored(&tokens).unwrap(), &wanted) < 1e-3);
        model.reset();
        let mut found = model.feed_scored(&tokens[..13]).unwrap();
        for token in &tokens[13..] {
            found.extend(model.feed(&[*token]).unwrap());
        }
        assert!(furthest(&found, &wanted) < 1e-3);
    }
}

fn whole(made: &Made, tokens: &[u32]) -> Vec<f32> {
    Model::open(folder(), &options(made)).unwrap().feed_scored(tokens).unwrap()
}

#[test]
fn a_loop_answers_the_same_in_any_pieces() {
    let (tokens, plain) = expected();
    let made = adapter("pieces", 3, false);
    let wanted = whole(&made, &tokens);
    assert!(furthest(&wanted, &plain) > 0.5);
    for expert_memory in [None, Some(200_000)] {
        let mut model = Model::open(folder(), &Options { expert_memory, ..options(&made) }).unwrap();
        let mut found = model.feed_scored(&tokens[..90]).unwrap();
        for token in &tokens[90..] {
            found.extend(model.feed(&[*token]).unwrap());
        }
        let gap = furthest(&found, &wanted);
        assert!(gap < 2e-3, "{expert_memory:?}: {gap}");
    }
}

#[test]
fn a_looped_conversation_comes_back() {
    let (tokens, _) = expected();
    let made = adapter("stored", 3, false);
    let wanted = whole(&made, &tokens);
    let shelf = std::env::temp_dir().join(format!("cogy-looped-{}", std::process::id()));
    let options = Options { sessions: Some(Sessions { folder: shelf.clone(), space: 50_000_000 }), ..options(&made) };
    let mut model = Model::open(folder(), &options).unwrap();
    model.feed(&tokens[..270]).unwrap();
    model.mark();
    model.store().unwrap();
    drop(model);
    let mut model = Model::open(folder(), &options).unwrap();
    assert_eq!(model.resume(&tokens).unwrap(), 270);
    let last = model.feed(&tokens[270..]).unwrap();
    assert!(furthest(&last, &wanted[wanted.len() - last.len()..]) < 2e-3);
    drop(model);
    let mut plain = Model::open(folder(), &Options { loops: None, ..options }).unwrap();
    assert_eq!(plain.resume(&tokens).unwrap(), 0);
    std::fs::remove_dir_all(shelf).unwrap();
}

#[test]
fn seats_keep_looped_conversations_apart() {
    let (tokens, _) = expected();
    let made = adapter("seats", 2, false);
    let wanted = whole(&made, &tokens);
    let mut model = Model::open(folder(), &Options { slots: 2, ..options(&made) }).unwrap();
    model.feed(&tokens[..150]).unwrap();
    model.sit(1).unwrap();
    model.feed(&tokens[40..200]).unwrap();
    model.sit(0).unwrap();
    let last = model.feed(&tokens[150..]).unwrap();
    assert!(furthest(&last, &wanted[wanted.len() - last.len()..]) < 2e-3);
}

#[test]
fn loops_read_on_the_neural_engine() {
    let made = adapter("neural", 3, false);
    let out = made.folder.join("neural");
    build(folder(), &out, |_, _| ()).unwrap();
    let tokens: Vec<u32> = (0..3072u32).map(|i| (i * 7 + i / 11) % 100 + 1).collect();
    let open = |neural| Model::open(folder(), &Options { context: 4096, neural, ..options(&made) }).unwrap();
    let wanted = open(None).feed(&tokens).unwrap();
    let mut both = open(Some(out.clone()));
    let gap = furthest(&both.feed(&tokens).unwrap(), &wanted);
    assert!(gap < 0.05, "{gap}");
    assert_eq!(both.neural().map(|n| n.tokens), Some(3072));
}

#[test]
fn unusable_loops_are_refused() {
    let made = adapter("refused", 2, false);
    let path = made.folder.join("loop_adapter_mlx.json");
    let said: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for (name, value, told) in [("core_start", json!(1), "n-gram layer"), ("core_end", json!(9), "does not have"), ("hidden_size", json!(65), "different model"),
        ("mixer_source", json!("layer_tap"), "mixer_source"), ("num_passes", json!(3), "no tensor pass.2"), ("mixer_layers", json!([2]), "does not run")] {
        let mut changed = said.clone();
        changed[name] = value;
        std::fs::write(&path, changed.to_string()).unwrap();
        let error = format!("{:#}", Model::open(folder(), &options(&made)).err().unwrap());
        assert!(error.contains(told), "{error}");
    }
}

#[test]
fn undoing_guesses_leaves_a_looped_state_exact() {
    let (tokens, _) = expected();
    let made = adapter("undo", 3, false);
    let wanted = whole(&made, &tokens);
    let draft = random_draft("undo");
    let mut model = Model::open(folder(), &Options { draft: Some(draft.clone()), ..options(&made) }).unwrap();
    model.feed(&tokens[..40]).unwrap();
    let mut at = 40;
    for (size, kept) in [(8, 3), (8, 1), (32, 32), (17, 7), (32, 2), (8, 8), (9, 1)] {
        let mut guess = tokens[at..at + size].to_vec();
        guess[kept..].iter_mut().for_each(|t| *t = (*t + 17) % 120);
        let found = model.verify(&guess).unwrap();
        let gap = furthest(&found[..kept * 128], &wanted[at * 128..(at + kept) * 128]);
        assert!(gap < 2e-3, "at {at}: {gap}");
        model.keep(kept).unwrap();
        at += kept;
    }
    std::fs::remove_dir_all(draft).unwrap();
}
