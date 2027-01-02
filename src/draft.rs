use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::gpu::{Buffer, Call, Gpu, Pass, Shape};
use crate::model::{dense_team, Matrix, multiply};
use crate::pack::pack_rows;
use crate::weights::{Packing, Weights};

const FLOAT: usize = 4;
const SIMDS: usize = 8;
const THREADS: usize = 32 * SIMDS;

const STEP: usize = 256;
const LATE: usize = 2048 + 2 * STEP;

const PACKED: Packing = Packing { bits: 8, group: 64 };

enum Large {
    Packed(Matrix),
    Plain(Buffer, [usize; 2]),
}

impl Large {
    fn open(gpu: &Gpu, weights: &Weights, name: &str, outputs: usize, inputs: usize) -> Result<Self> {
        let entry = weights.entry(name)?;
        ensure!(entry.dtype == "BF16" && entry.shape == [outputs, inputs], "the draft model's {name} is {} {:?}, not BF16 {outputs} x {inputs}", entry.dtype, entry.shape);
        if !inputs.is_multiple_of(PACKED.group) || !outputs.is_multiple_of(8) {
            return Ok(Self::Plain(gpu.tensor(weights, entry)?, [inputs, outputs]));
        }
        let each = inputs * 2;
        let share = outputs.div_ceil(std::thread::available_parallelism()?.get()) * each;
        let parts: Vec<[Vec<u8>; 3]> = std::thread::scope(|scope| {
            let workers: Vec<_> = weights.bytes(entry).chunks(share).map(|rows| scope.spawn(move || pack_rows(rows, PACKED.group, PACKED.bits))).collect();
            workers.into_iter().map(|w| w.join().expect("packing does not panic")).collect()
        });
        let [weight, scales, biases] = [0, 1, 2].map(|kind| {
            let bytes: Vec<u8> = parts.iter().flat_map(|part| &part[kind]).copied().collect();
            gpu.buffer(bytes.len()).inspect(|made| made.write(&bytes))
        });
        Ok(Self::Packed(Matrix { weight: weight?, scales: scales?, biases: biases?, packing: PACKED, inputs, outputs }))
    }

    fn apply(&self, pass: &mut Pass, x: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
        match self {
            Self::Packed(matrix) => multiply(pass, matrix, x, y, rows),
            Self::Plain(weight, sizes) => dense(pass, weight, *sizes, x, y, rows),
        }
    }
}

struct Conv {
    base: Buffer,
    shift: Buffer,
}

struct Layer {
    attention_norm: Buffer,
    attention_conv: Conv,
    query: Large,
    key: Buffer,
    value: Buffer,
    out: Large,
    query_norm: Buffer,
    key_norm: Buffer,
    inner_norm: Buffer,
    inner_conv: Conv,
    gate: Large,
    up: Large,
    down: Large,
    keys: Buffer,
    values: Buffer,
}

struct Sizes {
    hidden: usize,
    inner: usize,
    heads: usize,
    key_heads: usize,
    width: usize,
    window: usize,
    taps: usize,
    group: usize,
    rank: usize,
    eps: f32,
}

pub struct Draft {
    sizes: Sizes,
    pub base: usize,
    pub block: usize,
    pub mask: u32,
    pub sources: Vec<usize>,
    top: usize,
    weights: Weights,
    rates: Buffer,
    axes: Buffer,
    join: Large,
    join_norm: Buffer,
    layers: Vec<Layer>,
    norm: Buffer,
    project: Buffer,
}

pub struct Target {
    pub hidden: usize,
    pub vocabulary: usize,
    pub layers: usize,
    pub context: usize,
}

fn plain() -> Shape {
    Shape { plain: true, ..Shape::default() }
}

pub fn dense(pass: &mut Pass, weight: &Buffer, sizes: [usize; 2], x: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
    if let Some(done) = dense_team(pass, weight, sizes, [x, y], rows)? {
        return match rows - done {
            0 => Ok(()),
            left => dense(pass, weight, sizes, &x.at(done * sizes[0] * FLOAT), &y.at(done * sizes[1] * FLOAT), left),
        };
    }
    pass.rows("dense_matmul", Shape::default(), &[weight], sizes, x, y, rows)
}

impl Draft {
    pub fn open(folder: &Path, gpu: &Gpu, target: &Target) -> Result<Self> {
        let path = folder.join("config.json");
        let said: Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("{} cannot be read", path.display()))?)?;
        ensure!(said["architectures"][0] == "DFlash2DraftModel", "{} is not a DFlash2 draft model", folder.display());
        let count = |value: &Value, name: &str| value[name].as_u64().map(|n| n as usize).with_context(|| format!("the draft model's config has no {name}"));
        let flash = &said["dflash_config"];
        let plain_settings = said["attention_bias"] == false && said["hidden_act"] == "silu" && said["is_causal"] == true
            && flash["output_multiplier"] == 1.0 && flash["final_logit_softcapping"].is_null() && flash["attention_mode"] == "gqa"
            && said["rope_parameters"]["rope_type"] == "default" && said["rope_parameters"]["partial_rotary_factor"] == 1.0;
        ensure!(plain_settings, "the draft model uses settings this engine does not support");
        let sizes = Sizes {
            hidden: count(&said, "hidden_size")?,
            inner: count(&said, "intermediate_size")?,
            heads: count(&said, "num_attention_heads")?,
            key_heads: count(&said, "num_key_value_heads")?,
            width: count(&said, "head_dim")?,
            window: count(&said, "sliding_window")?,
            taps: count(flash, "conv_kernel_size")?,
            group: count(flash, "conv_group_size")?,
            rank: count(flash, "selector_rank")?,
            eps: said["rms_norm_eps"].as_f64().context("the draft model's config has no rms_norm_eps")? as f32,
        };
        let sources: Vec<usize> = flash["target_layer_ids"].as_array().context("the draft model names no target layers")?
            .iter().filter_map(|v| v.as_u64().map(|v| v as usize + 1)).collect();
        ensure!(sizes.hidden == target.hidden && count(&said, "vocab_size")? == target.vocabulary, "the draft model is for a different model");
        ensure!(!sources.is_empty() && sources.iter().all(|s| *s < target.layers), "the draft model reads layers the model does not have");
        ensure!(sizes.width.is_multiple_of(32) && sizes.width <= 256 && sizes.hidden.is_multiple_of(sizes.group), "the draft model's sizes are not supported");
        let weights = Weights::open(folder)?;
        let tensor = |name: &str, shape: &[usize]| {
            let entry = weights.entry(name)?;
            ensure!(entry.dtype == "BF16" && entry.shape == shape, "the draft model's {name} is {} {:?}, not BF16 {shape:?}", entry.dtype, entry.shape);
            gpu.tensor(&weights, entry)
        };
        let large = |name: &str, [outputs, inputs]: [usize; 2]| Large::open(gpu, &weights, name, outputs, inputs);
        let (h, inner) = (sizes.hidden, sizes.inner);
        let (wide, narrow) = (sizes.heads * sizes.width, sizes.key_heads * sizes.width);
        let conv = |name: String| Ok::<_, anyhow::Error>(Conv {
            base: tensor(&format!("{name}.base_kernel"), &[2, sizes.taps, h])?,
            shift: tensor(&format!("{name}.kernel_projection.weight"), &[2 * sizes.taps * h / sizes.group, h])?,
        });
        let kept = sizes.window + 2 * LATE + 4096;
        let layers = (0..count(&said, "num_hidden_layers")?)
            .map(|i| {
                let at = |name: &str, shape: &[usize]| tensor(&format!("layers.{i}.{name}.weight"), shape);
                let wider = |name: &str, shape: [usize; 2]| large(&format!("layers.{i}.{name}.weight"), shape);
                Ok(Layer {
                    attention_norm: at("input_layernorm", &[h])?,
                    attention_conv: conv(format!("layers.{i}.attention_conv"))?,
                    query: wider("self_attn.q_proj", [wide, h])?,
                    key: at("self_attn.k_proj", &[narrow, h])?,
                    value: at("self_attn.v_proj", &[narrow, h])?,
                    out: wider("self_attn.o_proj", [h, wide])?,
                    query_norm: at("self_attn.q_norm", &[sizes.width])?,
                    key_norm: at("self_attn.k_norm", &[sizes.width])?,
                    inner_norm: at("post_attention_layernorm", &[h])?,
                    inner_conv: conv(format!("layers.{i}.mlp_conv"))?,
                    gate: wider("mlp.gate_proj", [inner, h])?,
                    up: wider("mlp.up_proj", [inner, h])?,
                    down: wider("mlp.down_proj", [h, inner])?,
                    keys: gpu.buffer(target.context.min(kept) * narrow * 2)?,
                    values: gpu.buffer(target.context.min(kept) * narrow * 2)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let base = said["rope_parameters"]["rope_theta"].as_f64().context("the draft model has no rope_theta")?;
        let rates = gpu.buffer(sizes.width / 2 * FLOAT)?;
        rates.write(&(0..sizes.width / 2).map(|i| base.powf(-2.0 * i as f64 / sizes.width as f64) as f32).collect::<Vec<_>>());
        let axes = gpu.buffer(sizes.width / 2 * FLOAT)?;
        axes.clear();
        for name in ["predecessor_codebook", "successor_codebook"] {
            tensor(&format!("candidate_selector.{name}"), &[target.vocabulary, sizes.rank])?;
        }
        Ok(Self {
            base: 0,
            block: count(flash, "block_size")?,
            mask: count(flash, "mask_token_id")? as u32,
            top: count(flash, "selector_top_k")?,
            join: large("fc.weight", [h, h * sources.len()])?,
            join_norm: tensor("hidden_norm.weight", &[h])?,
            norm: tensor("norm.weight", &[h])?,
            project: tensor("candidate_selector.hidden_projection.weight", &[sizes.rank, h])?,
            rates,
            axes,
            sources,
            layers,
            weights,
            sizes,
        })
    }

    fn normalise(&self, pass: &mut Pass, x: &Buffer, weight: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
        let parameters = [self.sizes.hidden as u32, 1, self.sizes.eps.to_bits()];
        pass.groups(Call { kernel: "centered_norm", shape: plain(), buffers: &[x, weight, y], parameters: &parameters, local: &[] }, [1, rows, 1], 32)
    }

    fn turn(&self, pass: &mut Pass, [x, weight, y]: [&Buffer; 3], places: &Buffer, heads: usize, rows: usize) -> Result<()> {
        let width = self.sizes.width;
        let parameters = [width, heads, heads * width, width, width, self.sizes.eps.to_bits() as usize].map(|n| n as u32);
        pass.groups(Call { kernel: "head_norm_rotate", shape: plain(), buffers: &[x, weight, y, &self.rates, &self.axes, places], parameters: &parameters, local: &[] },
            [heads, rows, 1], 32)
    }

    fn remember(&self, pass: &mut Pass, layer: &Layer, x: &Buffer, places: &Buffer, past: usize, rows: usize) -> Result<()> {
        let narrow = self.sizes.key_heads * self.sizes.width;
        let sizes = [self.sizes.hidden, narrow];
        let key = pass.gpu.scratch("draft_key", rows * narrow * FLOAT)?;
        let turned = pass.gpu.scratch("draft_turned", rows * narrow * FLOAT)?;
        let value = pass.gpu.scratch("draft_value", rows * narrow * FLOAT)?;
        dense(pass, &layer.key, sizes, x, &key, rows)?;
        dense(pass, &layer.value, sizes, x, &value, rows)?;
        self.turn(pass, [&key, &layer.key_norm, &turned], places, self.sizes.key_heads, rows)?;
        for (from, to) in [(&turned, &layer.keys), (&value, &layer.values)] {
            pass.threads(Call { kernel: "store_half", shape: Shape::default(), buffers: &[from, &to.at((past - self.base) * narrow * 2)], parameters: &[], local: &[] },
                [rows * narrow, 1, 1])?;
        }
        Ok(())
    }

    pub fn learn(&self, pass: &mut Pass, features: &Buffer, places: &Buffer, past: usize, rows: usize) -> Result<()> {
        let h = self.sizes.hidden;
        let joined = pass.gpu.scratch("draft_joined", rows * h * FLOAT)?;
        let context = pass.gpu.scratch("draft_context", rows * h * FLOAT)?;
        self.join.apply(pass, features, &joined, rows)?;
        self.normalise(pass, &joined, &self.join_norm, &context, rows)?;
        self.layers.iter().try_for_each(|layer| self.remember(pass, layer, &context, places, past, rows))
    }

    fn convolve(&self, pass: &mut Pass, conv: &Conv, x: &Buffer, shift: &Buffer, y: &Buffer, side: u32) -> Result<()> {
        let parameters = [self.sizes.hidden as u32, self.sizes.taps as u32, self.sizes.group as u32, side];
        pass.threads(Call { kernel: "local_conv", shape: Shape::default(), buffers: &[x, shift, &conv.base, y], parameters: &parameters, local: &[] },
            [self.sizes.hidden, self.block, 1])
    }

    fn attend(&self, pass: &mut Pass, layer: &Layer, [x, y]: [&Buffer; 2], places: &Buffer, past: usize) -> Result<()> {
        let (rows, s) = (self.block, &self.sizes);
        let wide = s.heads * s.width;
        let query = pass.gpu.scratch("draft_query", rows * wide * FLOAT)?;
        let turned = pass.gpu.scratch("draft_query_turned", rows * wide * FLOAT)?;
        let segments = ((past + rows).min(s.window) / 128).clamp(1, 8);
        let parts = pass.gpu.scratch("draft_parts", rows * s.heads * segments * (s.width + 2) * FLOAT)?;
        let seen = pass.gpu.scratch("draft_seen", rows * wide * FLOAT)?;
        self.remember(pass, layer, x, places, past, rows)?;
        layer.query.apply(pass, x, &query, rows)?;
        self.turn(pass, [&query, &layer.query_norm, &turned], places, s.heads, rows)?;
        let parameters = [s.width, s.heads, s.key_heads, past - self.base, 1, 0, 0, segments, s.window].map(|n| n as u32);
        pass.groups(
            Call {
                kernel: "attention",
                shape: Shape::default(),
                buffers: &[&turned, &layer.keys, &layer.values, &parts],
                parameters: &parameters,
                local: &[SIMDS * s.width * FLOAT, 2 * SIMDS * FLOAT],
            },
            [s.heads * segments, rows, 1], THREADS)?;
        pass.threads(
            Call { kernel: "join_attention", shape: plain(), buffers: &[&parts, &seen], parameters: &[s.width as u32, s.heads as u32, segments as u32], local: &[] },
            [wide, rows, 1])?;
        layer.out.apply(pass, &seen, y, rows)
    }

    pub fn think(&self, pass: &mut Pass, state: &Buffer, places: &Buffer, past: usize) -> Result<[Buffer; 2]> {
        let (rows, h, inner) = (self.block, self.sizes.hidden, self.sizes.inner);
        let scratch = ["draft_normed", "draft_mixed", "draft_branch", "draft_result"];
        let [normed, mixed, branch, result] = {
            let mut made = Vec::with_capacity(4);
            for name in scratch {
                made.push(pass.gpu.scratch(name, rows * h * FLOAT)?);
            }
            made.try_into().map_err(|_| anyhow::anyhow!("scratch names changed"))?
        };
        let shifts = 2 * self.sizes.taps * h / self.sizes.group;
        let shift = pass.gpu.scratch("draft_shift", rows * shifts * FLOAT)?;
        let gate = pass.gpu.scratch("draft_gate", rows * inner * FLOAT)?;
        let up = pass.gpu.scratch("draft_up", rows * inner * FLOAT)?;
        for layer in &self.layers {
            for (norm, conv, attends) in [(&layer.attention_norm, &layer.attention_conv, true), (&layer.inner_norm, &layer.inner_conv, false)] {
                self.normalise(pass, state, norm, &normed, rows)?;
                dense(pass, &conv.shift, [h, shifts], &normed, &shift, rows)?;
                self.convolve(pass, conv, &normed, &shift, &mixed, 0)?;
                if attends {
                    self.attend(pass, layer, [&mixed, &branch], places, past)?;
                } else {
                    layer.gate.apply(pass, &mixed, &gate, rows)?;
                    layer.up.apply(pass, &mixed, &up, rows)?;
                    pass.threads(Call { kernel: "gate_units", shape: Shape::default(), buffers: &[&gate, &up], parameters: &[], local: &[] },
                        [rows * inner, 1, 1])?;
                    layer.down.apply(pass, &gate, &branch, rows)?;
                }
                self.convolve(pass, conv, &branch, &shift, &result, 1)?;
                pass.threads(Call { kernel: "add_floats", shape: Shape::default(), buffers: &[&result, state], parameters: &[], local: &[] },
                    [rows * h, 1, 1])?;
            }
        }
        let states = pass.gpu.scratch("draft_states", rows * self.sizes.rank * FLOAT)?;
        self.normalise(pass, state, &self.norm, &normed, rows)?;
        dense(pass, &self.project, [h, self.sizes.rank], &normed, &states, rows)?;
        Ok([normed, states])
    }

    pub fn choose(&self, anchor: u32, logits: &[f32], states: &[f32], vocabulary: usize) -> Result<Vec<(u32, f32)>> {
        let top = self.top;
        let found: Vec<Vec<(f32, u32)>> = std::thread::scope(|scope| {
            let workers: Vec<_> = logits.chunks_exact(vocabulary).map(|row| scope.spawn(move || best(row, top))).collect();
            workers.into_iter().map(|w| w.join().expect("ranking never panics")).collect()
        });
        let mut last = anchor;
        let mut path = Vec::with_capacity(found.len());
        for (candidates, state) in found.iter().zip(states.chunks_exact(self.sizes.rank)) {
            let from = self.weights.row("candidate_selector.predecessor_codebook", last as usize)?;
            let steer: Vec<f32> = from.iter().zip(state).map(|(a, b)| a * b).collect();
            let mut chosen = (f32::NEG_INFINITY, last);
            let mut scores = Vec::with_capacity(candidates.len());
            for (score, token) in candidates {
                let to = self.weights.row("candidate_selector.successor_codebook", *token as usize)?;
                let score = score + steer.iter().zip(&to).map(|(a, b)| a * b).sum::<f32>();
                scores.push(score);
                if score > chosen.0 {
                    chosen = (score, *token);
                }
            }
            last = chosen.1;
            path.push((last, 1.0 / scores.iter().map(|s| (s - chosen.0).exp()).sum::<f32>()));
        }
        Ok(path)
    }

    fn row(&self) -> usize {
        self.sizes.key_heads * self.sizes.width * 2
    }

    pub fn first(&self, at: usize) -> usize {
        at.saturating_sub(self.sizes.window + STEP) / STEP * STEP
    }

    pub fn is_full(&self, end: usize) -> bool {
        end - self.base > self.layers[0].keys.size() / self.row()
    }

    pub fn make_room(&mut self, past: usize, end: usize) {
        if !self.is_full(end) {
            return;
        }
        let row = self.row();
        let base = self.first(end.saturating_sub(LATE)).max(self.base);
        if past > base {
            for buffer in self.layers.iter().flat_map(|l| [&l.keys, &l.values]) {
                buffer.slide((base - self.base) * row, (past - base) * row);
            }
        }
        self.base = base;
    }

    pub fn recent(&self, at: usize) -> Vec<(Buffer, usize)> {
        let (row, first) = (self.row(), self.first(at));
        self.layers.iter().flat_map(|l| [&l.keys, &l.values]).map(|b| (b.at((first - self.base) * row), (at - first) * row)).collect()
    }

    pub fn moving(&mut self) -> Vec<&mut Buffer> {
        self.layers.iter_mut().flat_map(|l| [&mut l.keys, &mut l.values]).collect()
    }

    pub fn window(&self) -> usize {
        self.sizes.window
    }

    pub fn rank(&self) -> usize {
        self.sizes.rank
    }
}

const GUESS_COST: f32 = 0.35;
const CHECK_COSTS: [(usize, f32); 8] = [(1, 1.0), (2, 1.2), (3, 1.6), (4, 1.62), (5, 1.87), (6, 1.94), (7, 2.18), (8, 2.18)];

const REMEMBERED: f32 = 0.95;

pub struct Pace {
    tokens: f32,
    cost: f32,
    last: Option<(usize, f32)>,
}

impl Default for Pace {
    fn default() -> Self {
        Self { tokens: 12.0, cost: 10.0, last: None }
    }
}

impl Pace {
    pub fn arrive(&mut self, at: usize) {
        if let Some((from, cost)) = self.last.take()
            && (from + 1..=from + CHECK_COSTS.len()).contains(&at)
        {
            self.tokens = self.tokens * REMEMBERED + (at - from) as f32;
            self.cost = self.cost * REMEMBERED + cost;
        }
    }

    pub fn worthwhile(&mut self, at: usize, guesses: &[(u32, f32)]) -> usize {
        let pace = self.tokens / self.cost;
        let mut best = (f32::NEG_INFINITY, 0, 0.0);
        for (rows, cost) in CHECK_COSTS.into_iter().filter(|(rows, _)| *rows <= guesses.len() + 1) {
            let mut reach = 1.0;
            let expected: f32 = 1.0 + guesses[..rows - 1].iter().map(|(_, sure)| { reach *= sure; reach }).sum::<f32>();
            let worth = expected - pace * cost;
            if worth > best.0 {
                best = (worth, rows - 1, cost);
            }
        }
        self.last = Some((at, GUESS_COST + best.2));
        best.1
    }
}

fn best(row: &[f32], count: usize) -> Vec<(f32, u32)> {
    let mut kept: Vec<(f32, u32)> = Vec::with_capacity(count + 1);
    let mut bar = f32::NEG_INFINITY;
    for (token, score) in row.iter().enumerate() {
        if *score > bar {
            let at = kept.partition_point(|(s, _)| s >= score);
            kept.insert(at, (*score, token as u32));
            kept.truncate(count);
            if kept.len() == count {
                bar = kept[count - 1].0;
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_likely_guesses_are_checked() {
        let sure = |list: &[f32]| super::Pace::default().worthwhile(0, &list.iter().map(|s| (1, *s)).collect::<Vec<_>>());
        assert_eq!(sure(&[0.99; 7]), 7);
        assert_eq!(sure(&[0.02; 7]), 0);
        assert_eq!(sure(&[0.95, 0.9, 0.9, 0.05, 0.9, 0.9, 0.9]), 3);
        assert_eq!(sure(&[]), 0);
    }

    #[test]
    fn a_faster_pace_asks_for_surer_guesses() {
        let guesses = [(1, 0.6); 7];
        let mut slow = super::Pace { tokens: 6.0, cost: 10.0, last: None };
        let mut fast = super::Pace { tokens: 25.0, cost: 10.0, last: None };
        assert!(slow.worthwhile(0, &guesses) > fast.worthwhile(0, &guesses));
        slow.arrive(5);
        assert!(slow.tokens / slow.cost > 0.6);
    }

    #[test]
    fn best_scores_come_first() {
        assert_eq!(super::best(&[1.0, 5.0, -2.0, 4.0, 5.5], 3), [(5.5, 4), (5.0, 1), (4.0, 3)]);
    }
}
