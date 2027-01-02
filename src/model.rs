use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context, Result, ensure};

use crate::config::Config;
use crate::copy::Copier;
use crate::draft::{Draft, Pace, Target, dense};
use crate::loops::Loops;
use crate::neural::{self, Plates};
use crate::gpu::{Buffer, Call, Gpu, Pass, Shape};
use crate::pool::{Pool, Traffic};
use crate::session::{Mark, Shelf, shared};
use crate::image::Picture;
use crate::vision::Tower;
use crate::weights::{Packing, Rows, Weights};

pub const ROOT: &str = "language_model.model";
const FLOAT: usize = 4;
const SIMDS: usize = 8;
const THREADS: usize = 32 * SIMDS;
const CHUNK: usize = 2048;
const MARKS: usize = 6;
const ROOM: usize = 32768;
const SORTED_FROM: usize = 33;
pub const CHECKED: usize = 32;
const STARTED_EVERY: usize = 4;
const BLENDED: usize = 4;
const PADDED_FROM: usize = 4;
const LANES: usize = 4;
const NEAR: usize = 2 * CHUNK;
const STRIDE: usize = 8;
const LARGE_FROM: usize = 3 * CHUNK;
const TILED_FROM: usize = 4096;
const FEW: usize = 512;
const PLANNED_FROM: usize = 16;
const MOST_SLOTS: usize = 16;
const RING: usize = 8 * CHUNK;
const GROWN: usize = 2 * ROOM;
const SPARE: usize = 3 << 30;
const SHARE_OF_MEMORY: usize = 70;
const SAMPLE: usize = 64;
const PLAN: usize = 6 * 64;

#[derive(Clone)]
pub struct Matrix {
    pub weight: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    pub packing: Packing,
    pub inputs: usize,
    pub outputs: usize,
}

#[derive(Clone)]
struct Hyper {
    norm: Buffer,
    down: Matrix,
    up: Matrix,
    inject: Option<Matrix>,
}

#[derive(Clone)]
struct Kept {
    joined: Buffer,
    qkv: Buffer,
    decay: Buffer,
    write: Buffer,
    memory: Buffer,
}

#[derive(Clone)]
struct Linear {
    plates: Option<Arc<Plates>>,
    kept: Option<Kept>,
    qkv: Matrix,
    gate: Matrix,
    decay: Matrix,
    write: Matrix,
    conv: Buffer,
    log_rate: Buffer,
    rate_bias: Buffer,
    norm: Buffer,
    out: Matrix,
    recent: Buffer,
    memory: Buffer,
}

#[derive(Clone)]
struct Attention {
    plates: Option<Arc<Plates>>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    out: Matrix,
    query_norm: Buffer,
    key_norm: Buffer,
    index: Matrix,
    index_query_norm: Buffer,
    index_key_norm: Buffer,
    keys: Buffer,
    values: Buffer,
    index_keys: Buffer,
    index_blocks: Buffer,
    rates: Buffer,
    axes: Buffer,
}

enum Mixer {
    Linear(Box<Linear>),
    Attention(Box<Attention>),
}

#[derive(Clone)]
struct Units {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Units {
    fn tiled(&self) -> bool {
        [&self.gate, &self.up, &self.down].iter().all(|m| {
            m.packing.group.is_multiple_of(64) && m.inputs.is_multiple_of(64) && m.outputs.is_multiple_of(8)
        })
    }
}

#[derive(Clone)]
struct Experts {
    router: Buffer,
    units: Option<Units>,
    shared_gate: Matrix,
    shared_up: Matrix,
    shared_down: Matrix,
    shared_weight: Matrix,
}

struct Recall {
    multipliers: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    scale: f32,
    shards: Vec<Rows>,
    key: Matrix,
    value: Matrix,
    key_norm: Buffer,
    query_norm: Buffer,
    conv_norm: Buffer,
    conv: Buffer,
    recent: Buffer,
    kept: Option<Buffer>,
}

struct Layer {
    at: usize,
    turn: usize,
    recall: Option<Recall>,
    mixer_hyper: Hyper,
    mixer: Mixer,
    experts_hyper: Hyper,
    experts: Experts,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub context: usize,
    pub expert_memory: Option<usize>,
    pub experts: Option<PathBuf>,
    pub draft: Option<PathBuf>,
    pub sessions: Option<Sessions>,
    pub profiles: Option<PathBuf>,
    pub neural: Option<PathBuf>,
    pub loops: Option<PathBuf>,
    pub slots: usize,
    pub memory: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Self { context: 0, expert_memory: None, experts: None, draft: None, sessions: None, profiles: None, neural: None, loops: None, slots: 1, memory: None }
    }
}

#[derive(Clone, Debug)]
pub struct Sessions {
    pub folder: PathBuf,
    pub space: u64,
}

struct PictureToken {
    row: u32,
    column: u32,
    last: Option<u32>,
    seen: Vec<f32>,
}

const PICTURED: u32 = 1 << 31;

fn block_places(places: &[[u32; 3]], ratio: usize, blocks: std::ops::Range<usize>) -> Vec<[u32; 3]> {
    blocks.map(|block| places[block * ratio]).collect()
}

pub struct Model {
    pub config: Config,
    gpu: Gpu,
    lanes: Vec<Gpu>,
    weights: Weights,
    embedding: Rows,
    layers: Vec<Layer>,
    last_hyper: Hyper,
    head: Matrix,
    context: usize,
    room: usize,
    tokens: Vec<u32>,
    places: Vec<[u32; 3]>,
    pictures: HashMap<u32, PictureToken>,
    tower: Option<Tower>,
    usage: Vec<u64>,
    paged: Option<Paged>,
    draft: Option<Draft>,
    loops: Option<Loops>,
    held: usize,
    copier: Copier,
    steps: [Steps; 2],
    copied: bool,
    pace: Pace,
    later: usize,
    marks: Vec<Mark>,
    shelf: Option<Shelf>,
    seat: usize,
    parked: Vec<Option<Seat>>,
    fresh: Vec<usize>,
    neural: Neural,
    limit: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Neural {
    pub reads: usize,
    pub tokens: usize,
    pub seconds: f64,
}

struct Seat {
    buffers: Vec<Buffer>,
    drafted: usize,
    room: usize,
    tokens: Vec<u32>,
    places: Vec<[u32; 3]>,
    copier: Copier,
    pace: Pace,
    marks: Vec<Mark>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Steps {
    pub taken: usize,
    pub guessed: usize,
    pub accepted: usize,
}

struct Sorted {
    counts: [usize; 3],
    experts: Vec<u32>,
    sources: Vec<u32>,
    places: Vec<u32>,
}

impl Sorted {
    fn new(experts: &[u32], picks: usize) -> Self {
        let mut order: Vec<u32> = (0..experts.len() as u32).collect();
        order.sort_by_key(|pick| experts[*pick as usize]);
        let mut sorted = Self { counts: [0; 3], experts: Vec::new(), sources: Vec::new(), places: vec![0; experts.len()] };
        let mut left: Vec<&[u32]> = order.chunk_by(|a, b| experts[*a as usize] == experts[*b as usize]).collect();
        for (kind, block) in BLOCKS.iter().enumerate() {
            let before = sorted.experts.len();
            for of in &mut left {
                let rest = of.len() % block.rows;
                let whole = if rest >= block.padded_from { of.len() } else { of.len() - rest };
                let (now, later) = of.split_at(whole);
                now.chunks(block.rows).for_each(|picked| sorted.add(experts, picked, picks, block.rows));
                *of = later;
            }
            sorted.counts[kind] = sorted.experts.len() - before;
        }
        sorted
    }

    fn add(&mut self, experts: &[u32], block: &[u32], picks: usize, rows: usize) {
        self.experts.push(experts[block[0] as usize]);
        for i in 0..rows {
            let pick = block[i.min(block.len() - 1)];
            if i < block.len() {
                self.places[pick as usize] = self.sources.len() as u32;
            }
            self.sources.push(pick / picks as u32);
        }
    }
}

struct Paged {
    pool: Pool,
    units: Units,
}

struct Loader<'a> {
    gpu: &'a Gpu,
    weights: &'a Weights,
    config: &'a Config,
    block: Option<usize>,
}

impl Loader<'_> {
    fn dense(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let entry = self.weights.entry(name)?;
        ensure!(entry.dtype == "BF16" && entry.shape == shape, "{name} is {} {:?}, not BF16 {shape:?}", entry.dtype, entry.shape);
        self.gpu.tensor(self.weights, entry)
    }

    fn packed(&self, name: &str, lead: &[usize], inputs: usize, outputs: usize) -> Result<Matrix> {
        let weight = self.weights.entry(&format!("{name}.weight"))?;
        let scales = self.weights.entry(&format!("{name}.scales"))?;
        let biases = self.weights.entry(&format!("{name}.biases"))?;
        let rows: Vec<usize> = lead.iter().copied().chain([outputs]).collect();
        ensure!(weight.dtype == "U32" && weight.shape.len() == rows.len() + 1 && weight.shape.starts_with(&rows),
            "{name} is {} {:?}, not packed rows of {rows:?}", weight.dtype, weight.shape);
        ensure!(scales.dtype == "BF16" && biases.dtype == "BF16" && scales.shape == biases.shape
            && scales.shape.len() == rows.len() + 1 && scales.shape.starts_with(&rows), "{name} has unusable scales");
        Ok(Matrix {
            packing: Packing::of(name, inputs, weight.shape[rows.len()], scales.shape[rows.len()])?,
            weight: self.gpu.tensor(self.weights, weight)?,
            scales: self.gpu.tensor(self.weights, scales)?,
            biases: self.gpu.tensor(self.weights, biases)?,
            inputs,
            outputs,
        })
    }

    fn matrix(&self, name: &str, inputs: usize, outputs: usize) -> Result<Matrix> {
        self.packed(name, &[], inputs, outputs)
    }

    fn hyper(&self, name: &str, writes: bool) -> Result<Hyper> {
        let c = self.config;
        let wide = c.hidden * c.streams;
        Ok(Hyper {
            norm: self.dense(&format!("{name}.hc_norm.weight"), &[wide])?,
            down: self.matrix(&format!("{name}.input_mix_weight_down"), wide, c.stream_rank)?,
            up: self.matrix(&format!("{name}.input_mix_weight_up"), c.stream_rank, wide)?,
            inject: if writes { Some(self.matrix(&format!("{name}.block_inject_weight"), wide, c.streams)?) } else { None },
        })
    }

    fn kept(&self, channels: usize) -> Result<Option<Kept>> {
        let c = self.config;
        let (values, heads) = (c.linear_value_heads * c.linear_value_width, c.linear_value_heads);
        self.block.map(|rows| Ok(Kept {
            joined: self.gpu.buffer((rows + c.linear_taps - 1) * channels * FLOAT)?,
            qkv: self.gpu.buffer(rows * channels * FLOAT)?,
            decay: self.gpu.buffer(rows * heads * FLOAT)?,
            write: self.gpu.buffer(rows * heads * FLOAT)?,
            memory: self.gpu.buffer(values * c.linear_key_width * FLOAT)?,
        })).transpose()
    }

    fn again(&self, layer: &Layer, turn: usize) -> Result<Layer> {
        let mixer = match &layer.mixer {
            Mixer::Linear(l) => Mixer::Linear(Box::new(Linear {
                kept: self.kept(l.qkv.outputs)?,
                recent: self.gpu.buffer(l.recent.size())?,
                memory: self.gpu.buffer(l.memory.size())?,
                ..(**l).clone()
            })),
            Mixer::Attention(a) => Mixer::Attention(Box::new(Attention {
                keys: self.gpu.buffer(a.keys.size())?,
                values: self.gpu.buffer(a.values.size())?,
                index_keys: self.gpu.buffer(a.index_keys.size())?,
                index_blocks: self.gpu.buffer(a.index_blocks.size())?,
                ..(**a).clone()
            })),
        };
        Ok(Layer { at: layer.at, turn, recall: None, mixer_hyper: layer.mixer_hyper.clone(), mixer, experts_hyper: layer.experts_hyper.clone(), experts: layer.experts.clone() })
    }

    fn linear(&self, name: &str) -> Result<Linear> {
        let c = self.config;
        let values = c.linear_value_heads * c.linear_value_width;
        let channels = 2 * c.linear_key_heads * c.linear_key_width + values;
        let heads = c.linear_value_heads;
        let kept = self.kept(channels)?;
        Ok(Linear {
            plates: None,
            kept,
            qkv: self.matrix(&format!("{name}.in_proj_qkv"), c.hidden, channels)?,
            gate: self.matrix(&format!("{name}.in_proj_z"), c.hidden, values)?,
            decay: self.matrix(&format!("{name}.in_proj_a"), c.hidden, heads)?,
            write: self.matrix(&format!("{name}.in_proj_b"), c.hidden, heads)?,
            conv: self.dense(&format!("{name}.conv1d.weight"), &[channels, c.linear_taps, 1])?,
            log_rate: self.dense(&format!("{name}.A_log"), &[heads])?,
            rate_bias: self.dense(&format!("{name}.dt_bias"), &[heads])?,
            norm: self.dense(&format!("{name}.norm.weight"), &[c.linear_value_width])?,
            out: self.matrix(&format!("{name}.out_proj"), values, c.hidden)?,
            recent: self.gpu.buffer((c.linear_taps - 1) * channels * FLOAT)?,
            memory: self.gpu.buffer(values * c.linear_key_width * FLOAT)?,
        })
    }

    fn attention(&self, name: &str, context: usize) -> Result<Attention> {
        let c = self.config;
        let cached = c.key_heads * c.head_width;
        let rates = self.gpu.buffer(c.rotated / 2 * FLOAT)?;
        let turned: Vec<f32> = (0..c.rotated / 2).map(|i| (c.rope_base as f64).powf(-2.0 * i as f64 / c.rotated as f64) as f32).collect();
        rates.write(&turned);
        let axes = self.gpu.buffer(c.axes.len() * FLOAT)?;
        axes.write(&c.axes);
        Ok(Attention {
            plates: None,
            rates,
            axes,
            query: self.matrix(&format!("{name}.q_proj"), c.hidden, 2 * c.heads * c.head_width)?,
            key: self.matrix(&format!("{name}.k_proj"), c.hidden, cached)?,
            value: self.matrix(&format!("{name}.v_proj"), c.hidden, cached)?,
            out: self.matrix(&format!("{name}.o_proj"), c.heads * c.head_width, c.hidden)?,
            query_norm: self.dense(&format!("{name}.q_norm.weight"), &[c.head_width])?,
            key_norm: self.dense(&format!("{name}.k_norm.weight"), &[c.head_width])?,
            index: self.matrix(&format!("{name}.indexer.index_qk_proj"), c.hidden, (c.index_heads + 1) * c.index_width)?,
            index_query_norm: self.dense(&format!("{name}.indexer.q_layernorm.weight"), &[c.index_width])?,
            index_key_norm: self.dense(&format!("{name}.indexer.k_layernorm.weight"), &[c.index_width])?,
            keys: self.gpu.buffer(context * cached * 2)?,
            values: self.gpu.buffer(context * cached * 2)?,
            index_keys: self.gpu.buffer(RING * c.index_width * FLOAT)?,
            index_blocks: self.gpu.buffer(context.div_ceil(c.index_ratio) * c.index_width * FLOAT)?,
        })
    }

    fn units(&self, name: &str) -> Result<Units> {
        let c = self.config;
        let all = [c.experts];
        Ok(Units {
            gate: self.packed(&format!("{name}.switch_mlp.gate_proj"), &all, c.hidden, c.expert_width)?,
            up: self.packed(&format!("{name}.switch_mlp.up_proj"), &all, c.hidden, c.expert_width)?,
            down: self.packed(&format!("{name}.switch_mlp.down_proj"), &all, c.expert_width, c.hidden)?,
        })
    }

    fn paged(&self, budget: usize) -> Result<Paged> {
        let mut units = self.units(&format!("{ROOT}.layers.0.mlp"))?;
        let mut tensors = Vec::new();
        for unit in ["gate_proj", "up_proj", "down_proj"] {
            for part in ["weight", "scales", "biases"] {
                tensors.push((0..self.config.linear_layers.len())
                    .map(|i| self.weights.entry(&format!("{ROOT}.layers.{i}.mlp.switch_mlp.{unit}.{part}")).cloned())
                    .collect::<Result<Vec<_>>>()?);
            }
        }
        let pool = Pool::open(self.gpu, self.config.experts, tensors, budget)?;
        for (i, matrix) in [&mut units.gate, &mut units.up, &mut units.down].into_iter().enumerate() {
            matrix.weight = pool.part(3 * i).clone();
            matrix.scales = pool.part(3 * i + 1).clone();
            matrix.biases = pool.part(3 * i + 2).clone();
        }
        Ok(Paged { pool, units })
    }

    fn experts(&self, name: &str, mapped: bool) -> Result<Experts> {
        let c = self.config;
        Ok(Experts {
            router: self.dense(&format!("{name}.gate.weight"), &[c.experts, c.hidden])?,
            units: if mapped { Some(self.units(name)?) } else { None },
            shared_gate: self.matrix(&format!("{name}.shared_expert.gate_proj"), c.hidden, c.shared_width)?,
            shared_up: self.matrix(&format!("{name}.shared_expert.up_proj"), c.hidden, c.shared_width)?,
            shared_down: self.matrix(&format!("{name}.shared_expert.down_proj"), c.shared_width, c.hidden)?,
            shared_weight: self.matrix(&format!("{name}.shared_expert_gate"), c.hidden, 1)?,
        })
    }

    fn recall(&self, name: &str) -> Result<Recall> {
        let c = self.config;
        let wide = c.hidden * c.streams;
        let table = format!("{name}.ple_embedding");
        let heads = (c.gram - 1) * c.gram_heads;
        ensure!(c.recall_width.is_multiple_of(heads), "ple_embed_dim does not divide over the n-gram heads");
        let multipliers = self.weights.integers(&format!("{table}.layer_multipliers"))?;
        let sizes = self.weights.integers(&format!("{table}.ngram_heads_vocab_sizes"))?;
        let offsets = self.weights.integers(&format!("{table}.ngram_heads_offsets"))?;
        ensure!(multipliers.len() == c.gram && sizes.len() == heads && offsets.len() == heads && sizes.iter().all(|s| *s > 0),
            "{table} has unusable hash constants");
        let scale = self.weights.floats(&format!("{table}.ngram_embedding.weight_scale"))?;
        let shards = (0..c.gram_shards)
            .map(|i| Rows::open(self.weights, &format!("{table}.ngram_embedding.shards.{i}"), c.recall_width / heads))
            .collect::<Result<Vec<_>>>()?;
        let rows: usize = shards.iter().map(|s| s.count).sum();
        ensure!(offsets.iter().zip(&sizes).all(|(o, s)| *o >= 0 && (o + s) as usize <= rows), "{table} is shorter than its hash range");
        Ok(Recall {
            multipliers,
            sizes,
            offsets,
            scale: *scale.first().context("the n-gram table has no scale")?,
            shards,
            key: self.matrix(&format!("{name}.key_proj"), c.recall_width, wide)?,
            value: self.matrix(&format!("{name}.value_proj"), c.recall_width, c.hidden)?,
            key_norm: self.dense(&format!("{name}.norm_key.weight"), &[wide])?,
            query_norm: self.dense(&format!("{name}.norm_query.weight"), &[wide])?,
            conv_norm: self.dense(&format!("{name}.norm_conv.weight"), &[wide])?,
            conv: self.dense(&format!("{name}.conv1d.weight"), &[wide, c.recall_taps, 1])?,
            recent: self.gpu.buffer((c.recall_taps - 1) * c.gram * wide * FLOAT)?,
            kept: self.block.map(|rows| self.gpu.buffer((rows + (c.recall_taps - 1) * c.gram) * wide * FLOAT)).transpose()?,
        })
    }
}

fn call<'a>(kernel: &'static str, buffers: &'a [&'a Buffer], parameters: &'a [u32]) -> Call<'a> {
    Call { kernel, shape: Shape::default(), buffers, parameters, local: &[] }
}

pub fn multiply(pass: &mut Pass, m: &Matrix, x: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
    if rows > 1 {
        let shape = Shape { bits: m.packing.bits as u32, group: m.packing.group as u32, ..Shape::default() };
        let tiled = rows / 8 * 8;
        let fits = m.packing.group.is_multiple_of(64) && m.inputs.is_multiple_of(64) && m.outputs.is_multiple_of(8);
        let split = match (m.inputs, m.outputs) {
            (4096.., 1024..8192) => 4,
            (1024.., 4096..8192) => 2,
            (..=512, 1024..4096) => 4,
            _ => 0,
        };
        let large = m.inputs >= 1024 && m.outputs >= 2048;
        if fits && large && (PADDED_FROM..8).contains(&rows) && x.size() >= 8 * m.inputs * FLOAT && y.size() >= 8 * m.outputs * FLOAT {
            return multiply(pass, m, x, y, 8);
        }
        if fits && rows == 8 && split > 0 {
            return pass.groups(
                Call {
                    kernel: "quantized_matmul_split",
                    shape,
                    buffers: &[&m.weight, &m.scales, &m.biases, x, y],
                    parameters: &[m.inputs as u32, m.outputs as u32],
                    local: &[split * 8 * 64 * FLOAT, split * 64 * FLOAT],
                },
                [m.outputs / 8, 1, 1], 32 * split);
        }
        if fits && m.outputs * tiled / 8 >= TILED_FROM {
            if let Some(done) = shares(pass, shape, [&m.weight, &m.scales, &m.biases, x, y], [m.inputs, m.outputs], rows)? {
                return match rows - done {
                    0 => Ok(()),
                    left => multiply(pass, m, &x.at(done * m.inputs * FLOAT), &y.at(done * m.outputs * FLOAT), left),
                };
            }
            let (block, at_once) = BLOCKS.into_iter().filter(|b| m.outputs.is_multiple_of(b.outputs)).find_map(|b| Some((b, rows / b.rows)).filter(|(_, n)| *n > 0)).context("no kernel fits")?;
            block.run(pass, m, [x, y], None, at_once)?;
            let done = at_once * block.rows;
            return match rows - done {
                0 => Ok(()),
                left => multiply(pass, m, &x.at(done * m.inputs * FLOAT), &y.at(done * m.outputs * FLOAT), left),
            };
        }
        return pass.rows("quantized_matmul_rows", shape, &[&m.weight, &m.scales, &m.biases], [m.inputs, m.outputs], x, y, rows);
    }
    if m.inputs >= 4096 && m.outputs >= 1024 {
        let shape = Shape { bits: m.packing.bits as u32, group: m.packing.group as u32, ..Shape::default() };
        return pass.groups(
            Call {
                kernel: "quantized_matmul_parts",
                shape,
                buffers: &[&m.weight, &m.scales, &m.biases, x, y],
                parameters: &[m.inputs as u32, m.outputs as u32],
                local: &[8 * FLOAT],
            },
            [m.outputs.div_ceil(2), 1, 1], 256);
    }
    multiply_experts(pass, m, x, y, rows, None, 1)
}

#[derive(Clone, Copy)]
struct Block {
    kernel: &'static str,
    rows: usize,
    outputs: usize,
    across: usize,
    tile: usize,
    padded_from: usize,
}

const PAD: [usize; 2] = [97, 17];

const BLOCKS: [Block; 3] = [
    Block { kernel: "quantized_matmul_team", rows: 128, outputs: 32, across: 32, tile: 2 * 32 * 64, padded_from: PAD[0] },
    Block { kernel: "quantized_matmul_wide", rows: 32, outputs: 16, across: 64, tile: 4 * 16 * 64, padded_from: PAD[1] },
    Block { kernel: "quantized_matmul_tiles", rows: 8, outputs: 8, across: 32, tile: 4 * 8 * 64, padded_from: 1 },
];

impl Block {
    fn run(&self, pass: &mut Pass, m: &Matrix, [x, y]: [&Buffer; 2], experts: Option<&Buffer>, count: usize) -> Result<()> {
        let shape = Shape { bits: m.packing.bits as u32, group: m.packing.group as u32, gather: experts.is_some(), ..Shape::default() };
        let mut buffers = vec![&m.weight, &m.scales, &m.biases, x, y];
        buffers.extend(experts);
        pass.groups(Call { kernel: self.kernel, shape, buffers: &buffers, parameters: &[m.inputs as u32, m.outputs as u32], local: &[self.tile * FLOAT] },
            [m.outputs.div_ceil(self.across), count, 1], 128)
    }
}

fn shares(pass: &mut Pass, shape: Shape, buffers: [&Buffer; 5], [inputs, outputs]: [usize; 2], rows: usize) -> Result<Option<usize>> {
    let blocks = rows / 32;
    if blocks == 0 || !outputs.is_multiple_of(16) || inputs < 512 || outputs / 16 * blocks >= FEW {
        return Ok(None);
    }
    pass.groups(Call { kernel: "quantized_matmul_shares", shape, buffers: &buffers, parameters: &[inputs as u32, outputs as u32], local: &[4 * 16 * 64 * FLOAT, 4 * 512 * FLOAT] },
        [outputs / 16, blocks, 1], 128)?;
    Ok(Some(blocks * 32))
}

pub fn dense_team(pass: &mut Pass, weight: &Buffer, [inputs, outputs]: [usize; 2], [x, y]: [&Buffer; 2], rows: usize) -> Result<Option<usize>> {
    let team = &BLOCKS[0];
    if !inputs.is_multiple_of(64) || !outputs.is_multiple_of(team.outputs) {
        return Ok(None);
    }
    let shape = Shape { bits: 16, group: 64, ..Shape::default() };
    let buffers = [weight, weight, weight, x, y];
    let count = rows / team.rows;
    if let Some(done) = shares(pass, shape, buffers, [inputs, outputs], rows)? {
        return Ok(Some(done));
    }
    if count == 0 {
        return Ok(None);
    }
    pass.groups(Call { kernel: team.kernel, shape, buffers: &buffers, parameters: &[inputs as u32, outputs as u32], local: &[team.tile * FLOAT] },
        [outputs / team.across, count, 1], 128)?;
    Ok(Some(count * team.rows))
}

fn multiply_experts(pass: &mut Pass, m: &Matrix, x: &Buffer, y: &Buffer, rows: usize, experts: Option<&Buffer>, repeat: usize) -> Result<()> {
    let shape = Shape { bits: m.packing.bits as u32, group: m.packing.group as u32, gather: experts.is_some(), ..Shape::default() };
    let mut buffers = vec![&m.weight, &m.scales, &m.biases, x, y];
    buffers.extend(experts);
    let parameters = [m.inputs as u32, m.outputs as u32, repeat as u32];
    if experts.is_some() && m.outputs.is_multiple_of(4) {
        return pass.groups(Call { kernel: "quantized_matmul_fours", shape, buffers: &buffers, parameters: &parameters, local: &[] },
            [m.outputs.div_ceil(16), rows, 1], 128);
    }
    pass.groups(Call { kernel: "quantized_matmul", shape, buffers: &buffers, parameters: &parameters, local: &[] },
        [m.outputs.div_ceil(SIMDS), rows, 1], THREADS)
}

fn centered_norm(pass: &mut Pass, c: &Config, x: &Buffer, weight: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
    pass.groups(call("centered_norm", &[x, weight, y], &[c.hidden as u32, c.streams as u32, c.eps.to_bits()]), [c.streams, rows, 1], 32)
}

struct Write {
    branch: Buffer,
    weights: Buffer,
}

fn hyper_read(pass: &mut Pass, c: &Config, hyper: &Hyper, state: &Buffer, mixed: &Buffer, rows: usize, write: Option<Write>) -> Result<Option<Buffer>> {
    let wide = c.hidden * c.streams;
    let normed = pass.gpu.scratch("normed", rows * wide * FLOAT)?;
    match &write {
        Some(w) => pass.groups(
            Call { local: &[4 * FLOAT], ..call("write_norm", &[state, &w.branch, &w.weights, &hyper.norm, &normed], &[c.hidden as u32, c.streams as u32, c.eps.to_bits()]) },
            [c.streams, rows, 1], 128)?,
        None => centered_norm(pass, c, state, &hyper.norm, &normed, rows)?,
    }
    let weights = match &hyper.inject {
        Some(inject) => {
            let weights = pass.gpu.scratch("inject", rows * c.streams * FLOAT)?;
            multiply(pass, inject, &normed, &weights, rows)?;
            Some(weights)
        }
        None => None,
    };
    let low = pass.gpu.scratch("low", rows.max(8) * c.stream_rank * FLOAT)?;
    if rows < SORTED_FROM {
        let down = &hyper.down;
        let shape = Shape { bits: down.packing.bits as u32, group: down.packing.group as u32, squash: c.streams as u32, ..Shape::default() };
        pass.rows("quantized_matmul_rows", shape, &[&down.weight, &down.scales, &down.biases], [down.inputs, down.outputs], &normed, &low, rows)?;
    } else {
        multiply(pass, &hyper.down, &normed, &low, rows)?;
        pass.threads(call("squash", &[&low], &[c.streams as u32]), [rows * c.stream_rank, 1, 1])?;
    }
    let up = &hyper.up;
    let tiled = up.packing.group.is_multiple_of(64) && up.inputs.is_multiple_of(64) && c.hidden.is_multiple_of(16) && c.streams == 4;
    if tiled && (PADDED_FROM..=8).contains(&rows) && low.size() >= 8 * c.stream_rank * FLOAT {
        let shape = Shape { bits: up.packing.bits as u32, group: up.packing.group as u32, rows: rows as u32, ..Shape::default() };
        let local = [8 * 8 * 64 * FLOAT, 8 * 64 * FLOAT];
        pass.groups(Call { kernel: "hyper_blend_tiles", shape, buffers: &[&up.weight, &up.scales, &up.biases, &low, &normed, mixed],
            parameters: &[up.inputs as u32, c.hidden as u32, c.streams as u32], local: &local }, [c.hidden / 16, 1, 1], THREADS)?;
        return Ok(weights);
    }
    if rows < SORTED_FROM {
        let up = &hyper.up;
        let full = rows / BLENDED * BLENDED;
        for (from, count, each) in [(0, full, BLENDED), (full, rows - full, rows - full)] {
            if count > 0 {
                let [low, normed, mixed] = [(&low, c.stream_rank), (&normed, wide), (mixed, c.hidden)].map(|(b, size)| b.at(from * size * FLOAT));
                let shape = Shape { bits: up.packing.bits as u32, group: up.packing.group as u32, rows: each as u32, ..Shape::default() };
                let parameters = [up.inputs as u32, c.hidden as u32, c.streams as u32];
                pass.groups(Call { kernel: "hyper_blend", shape, buffers: &[&up.weight, &up.scales, &up.biases, &low, &normed, &mixed], parameters: &parameters, local: &[] },
                    [c.hidden.div_ceil(8), count / each, 1], 256)?;
            }
        }
        return Ok(weights);
    }
    let mix = pass.gpu.scratch("mix", rows * wide * FLOAT)?;
    multiply(pass, &hyper.up, &low, &mix, rows)?;
    pass.threads(call("hyper_mix", &[&normed, &mix, mixed], &[c.hidden as u32, c.streams as u32]), [c.hidden, rows, 1])?;
    Ok(weights)
}

fn hyper_write(pass: &mut Pass, c: &Config, state: &Buffer, write: &Write, rows: usize) -> Result<()> {
    pass.threads(call("hyper_write", &[state, &write.branch, &write.weights], &[c.hidden as u32, c.streams as u32]), [c.hidden, c.streams, rows])
}

fn convolve(pass: &mut Pass, conv: &Buffer, recent: &Buffer, joined: &Buffer, out: &Buffer,
            [channels, taps, dilation, rows]: [usize; 4]) -> Result<()> {
    let kept = (taps - 1) * dilation * channels;
    pass.threads(call("causal_conv", &[joined, conv, out], &[channels as u32, taps as u32, dilation as u32]), [channels, rows, 1])?;
    pass.threads(call("copy_floats", &[&joined.at(rows * channels * FLOAT), recent], &[]), [kept, 1, 1])
}

fn linear(pass: &mut Pass, c: &Config, l: &Linear, x: &Buffer, y: &Buffer, rows: usize, held: bool, turn: Option<&Turn>) -> Result<()> {
    let (heads, width) = (c.linear_value_heads, c.linear_value_width);
    let channels = l.qkv.outputs;
    let kept = c.linear_taps - 1;
    let [joined, qkv, decay, write] = match l.kept.as_ref().filter(|_| held) {
        Some(k) => {
            pass.threads(call("copy_floats", &[&l.memory, &k.memory], &[]), [heads * width * c.linear_key_width, 1, 1])?;
            [k.joined.clone(), k.qkv.clone(), k.decay.clone(), k.write.clone()]
        }
        None => [
            pass.gpu.scratch("joined", (rows + kept) * channels * FLOAT)?,
            pass.gpu.scratch("qkv", rows * channels * FLOAT)?,
            pass.gpu.scratch("decay", rows * heads * FLOAT)?,
            pass.gpu.scratch("write", rows * heads * FLOAT)?,
        ],
    };
    let gate = pass.gpu.scratch("gate", rows * heads * width * FLOAT)?;
    let read = pass.gpu.scratch("read", rows * heads * width * FLOAT)?;
    let fresh = joined.at(kept * channels * FLOAT);
    match (turn, &l.plates) {
        (Some(turn), Some(plates)) => {
            plates.before(pass, x, &[&fresh, &gate], rows)?;
            turn.wait()?;
        }
        _ => {
            multiply(pass, &l.qkv, x, &fresh, rows)?;
            multiply(pass, &l.gate, x, &gate, rows)?;
        }
    }
    pass.threads(call("copy_floats", &[&l.recent, &joined], &[]), [kept * channels, 1, 1])?;
    multiply(pass, &l.decay, x, &decay, rows)?;
    multiply(pass, &l.write, x, &write, rows)?;
    convolve(pass, &l.conv, &l.recent, &joined, &qkv, [channels, c.linear_taps, 1, rows])?;
    pass.groups(call("unit_norm", &[&qkv], &[c.linear_key_width as u32, c.linear_key_heads as u32, channels as u32]),
        [2 * c.linear_key_heads, rows, 1], 32)?;
    remember(pass, c, l, [&qkv, &decay, &write], &read, rows)?;
    pass.groups(call("gated_norm", &[&read, &gate, &l.norm], &[width as u32, heads as u32, c.eps.to_bits()]), [heads, rows, 1], 32)?;
    match (turn, &l.plates) {
        (Some(turn), Some(plates)) => plates.after(pass, &read, y, rows, || turn.pass()),
        _ => multiply(pass, &l.out, &read, y, rows),
    }
}

fn remember(pass: &mut Pass, c: &Config, l: &Linear, [qkv, decay, write]: [&Buffer; 3], read: &Buffer, rows: usize) -> Result<()> {
    let (heads, width) = (c.linear_value_heads, c.linear_value_width);
    let parameters = |rows: usize| [rows, c.linear_key_heads, heads, c.linear_key_width, width].map(|n| n as u32);
    let blocks = if rows >= PLANNED_FROM && c.linear_key_width == 128 && width.is_multiple_of(8) { rows / 8 } else { 0 };
    let done = blocks * 8;
    let stride = l.qkv.outputs;
    if blocks > 0 {
        let parameters = parameters(done);
        let tiles = pass.gpu.scratch("delta_tiles", done * stride * FLOAT)?;
        let plan = pass.gpu.scratch("delta_plan", blocks * heads * PLAN * FLOAT)?;
        pass.threads(call("delta_tiles", &[qkv, &tiles], &[stride as u32]), [stride / 4, done, 1])?;
        pass.groups(Call { local: &[144 * FLOAT], ..call("delta_plan", &[&tiles, decay, write, &l.log_rate, &l.rate_bias, &plan], &parameters) }, [heads, blocks, 1], 32)?;
        pass.groups(call("delta_memory", &[&tiles, &plan, &l.memory, read], &parameters), [width.div_ceil(8 * SIMDS), heads, 1], THREADS)?;
    }
    if done < rows {
        let [qkv, decay, write, read] = [(qkv, stride), (decay, heads), (write, heads), (read, heads * width)].map(|(b, each)| b.at(done * each * FLOAT));
        pass.groups(call("gated_delta", &[&qkv, &decay, &write, &l.log_rate, &l.rate_bias, &l.memory, &read], &parameters(rows - done)),
            [width.div_ceil(4 * SIMDS), heads, 1], THREADS)?;
    }
    Ok(())
}

struct Places {
    rows: Buffer,
    blocks: Buffer,
}

struct Rotation<'a> {
    places: &'a Buffer,
    width: usize,
    heads: usize,
    row_stride: usize,
    head_stride: usize,
}

fn rotate(pass: &mut Pass, c: &Config, a: &Attention, [x, norm, y]: [&Buffer; 3], rows: usize, r: Rotation) -> Result<()> {
    let parameters = [r.width as u32, r.heads as u32, r.row_stride as u32, r.head_stride as u32, c.rotated as u32, c.eps.to_bits()];
    pass.groups(call("head_norm_rotate", &[x, norm, y, &a.rates, &a.axes, r.places], &parameters), [r.heads, rows, 1], 32)
}

fn around(from: usize, count: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let at = from % RING;
    let first = count.min(RING - at);
    [(at, 0, first), (0, first, count - first)].into_iter().filter(|(_, _, count)| *count > 0)
}

fn pool(pass: &mut Pass, c: &Config, a: &Attention, places: &Buffer, done: usize, complete: usize) -> Result<()> {
    if complete <= done {
        return Ok(());
    }
    let (width, ratio) = (c.index_width, c.index_ratio);
    let pooled = pass.gpu.scratch("pooled", (complete - done) * width * FLOAT)?;
    for (at, from, count) in around(done * ratio, (complete - done) * ratio) {
        pass.threads(call("pool_blocks", &[&a.index_keys.at(at * width * FLOAT), &pooled.at(from / ratio * width * FLOAT)], &[width as u32, ratio as u32]),
            [width, count / ratio, 1])?;
    }
    rotate(pass, c, a, [&pooled, &a.index_key_norm, &a.index_blocks.at(done * width * FLOAT)], complete - done,
        Rotation { places: places, width, heads: 1, row_stride: width, head_stride: width })
}

fn select(pass: &mut Pass, c: &Config, a: &Attention, x: &Buffer, places: &Places, past: usize, rows: usize) -> Result<Option<Buffer>> {
    let (width, ratio) = (c.index_width, c.index_ratio);
    let stride = a.index.outputs;
    let projected = pass.gpu.scratch("index", rows * stride * FLOAT)?;
    multiply(pass, &a.index, x, &projected, rows)?;
    for (at, from, count) in around(past, rows) {
        pass.threads(call("copy_columns", &[&projected.at((from * stride + c.index_heads * width) * FLOAT), &a.index_keys.at(at * width * FLOAT)],
            &[stride as u32, width as u32]), [width, count, 1])?;
    }
    let (done, complete) = (past / ratio, (past + rows) / ratio);
    pool(pass, c, a, &places.blocks, done, complete)?;
    if complete <= c.index_blocks {
        return Ok(None);
    }
    let queries = pass.gpu.scratch("index_queries", rows * c.index_heads * width * FLOAT)?;
    let scores = pass.gpu.scratch("index_scores", rows * complete * FLOAT)?;
    let selected = pass.gpu.scratch("selected", rows * c.index_blocks * FLOAT)?;
    rotate(pass, c, a, [&projected, &a.index_query_norm, &queries], rows,
        Rotation { places: &places.rows, width, heads: c.index_heads, row_stride: stride, head_stride: width })?;
    let parameters = [width as u32, c.index_heads as u32, complete as u32];
    let together = if c.index_heads == 4 { 2 } else { 1 };
    if (c.index_heads == 4 || c.index_heads.is_multiple_of(8)) && width.is_multiple_of(8) && complete >= 8 && rows.is_multiple_of(together) {
        pass.groups(Call { kernel: "score_tiles", shape: Shape::default(), buffers: &[&queries, &a.index_blocks, &scores], parameters: &parameters,
            local: &[64 * FLOAT] }, [complete.div_ceil(8), rows / together, 1], 32)?;
    } else {
        pass.threads(call("score_blocks", &[&queries, &a.index_blocks, &scores], &parameters), [complete, rows, 1])?;
    }
    pass.groups(
        Call {
            kernel: "select_blocks",
            shape: Shape::default(),
            buffers: &[&scores, &selected],
            parameters: &[complete as u32, c.index_blocks as u32, past as u32, ratio as u32],
            local: &[2048 * FLOAT, 512 * FLOAT, 4 * FLOAT],
        },
        [rows, 1, 1], 256)?;
    Ok(Some(selected))
}

fn attention(pass: &mut Pass, c: &Config, a: &Attention, [x, y]: [&Buffer; 2], places: &Places, past: usize, rows: usize, turn: Option<&Turn>) -> Result<()> {
    let (width, heads) = (c.head_width, c.heads);
    let cached = c.key_heads * width;
    let projected = pass.gpu.scratch("projected", rows * a.query.outputs * FLOAT)?;
    let queries = pass.gpu.scratch("queries", rows * heads * width * FLOAT)?;
    let raw = pass.gpu.scratch("raw", rows * cached * FLOAT)?;
    let turned = pass.gpu.scratch("turned", rows * cached * FLOAT)?;
    let seen = pass.gpu.scratch("seen", rows * heads * width * FLOAT)?;
    let value = pass.gpu.scratch("value", rows * cached * FLOAT)?;
    match (turn, &a.plates) {
        (Some(turn), Some(plates)) => {
            plates.before(pass, x, &[&projected, &raw, &value], rows)?;
            turn.wait()?;
        }
        _ => {
            multiply(pass, &a.query, x, &projected, rows)?;
            multiply(pass, &a.key, x, &raw, rows)?;
            multiply(pass, &a.value, x, &value, rows)?;
        }
    }
    let selected = select(pass, c, a, x, places, past, rows)?;
    rotate(pass, c, a, [&projected, &a.query_norm, &queries], rows,
        Rotation { places: &places.rows, width, heads, row_stride: a.query.outputs, head_stride: 2 * width })?;
    rotate(pass, c, a, [&raw, &a.key_norm, &turned], rows,
        Rotation { places: &places.rows, width, heads: c.key_heads, row_stride: cached, head_stride: width })?;
    pass.threads(call("store_half", &[&value, &a.values.at(past * cached * 2)], &[]), [rows * cached, 1, 1])?;
    pass.threads(call("store_half", &[&turned, &a.keys.at(past * cached * 2)], &[]), [rows * cached, 1, 1])?;
    let reach = if selected.is_some() { c.index_blocks * c.index_ratio } else { past + rows };
    let segments = (reach / 64).clamp(1, if rows <= CHECKED { 16 } else { 1 });
    let parts = pass.gpu.scratch("attention_parts", rows * heads * segments * (width + 2) * FLOAT)?;
    let mut buffers = vec![&queries, &a.keys, &a.values, &parts];
    buffers.extend(&selected);
    let blocks = (past + rows) / c.index_ratio;
    let parameters = [width, heads, c.key_heads, past, c.index_ratio, c.index_blocks, blocks, segments, past + rows].map(|n| n as u32);
    let shape = Shape { sparse: selected.is_some(), ..Shape::default() };
    if rows > CHECKED && width == 256 && heads == 8 * c.key_heads {
        let local = [8 * 256 * FLOAT, 8 * 256 * FLOAT, 2 * 64 * FLOAT, SIMDS * 8 * 64 * 2];
        pass.groups(Call { kernel: "attention_tiles", shape, buffers: &buffers, parameters: &parameters, local: &local }, [c.key_heads, rows, 1], THREADS)?;
    } else {
        pass.groups(
            Call { kernel: "attention", shape, buffers: &buffers, parameters: &parameters, local: &[SIMDS * width * FLOAT, 2 * SIMDS * FLOAT] },
            [heads * segments, rows, 1], THREADS)?;
    }
    pass.threads(call("join_attention", &[&parts, &seen, &projected], &[width as u32, heads as u32, segments as u32]), [heads * width, rows, 1])?;
    match (turn, &a.plates) {
        (Some(turn), Some(plates)) => plates.after(pass, &seen, y, rows, || turn.pass()),
        _ => multiply(pass, &a.out, &seen, y, rows),
    }
}

fn route(pass: &mut Pass, c: &Config, e: &Experts, x: &Buffer, chosen: &Buffer, rows: usize) -> Result<()> {
    let logits = pass.gpu.scratch("routes", rows * c.experts * FLOAT)?;
    let weights = pass.gpu.scratch("route_weights", rows * c.picks * FLOAT)?;
    dense(pass, &e.router, [c.hidden, c.experts], x, &logits, rows)?;
    let kernel = if c.experts == 256 && c.picks == 8 { "route_few" } else { "route" };
    pass.groups(call(kernel, &[&logits, chosen, &weights], &[c.experts as u32, c.picks as u32]), [rows, 1, 1], 32)
}

enum Chosen<'a> {
    Each(&'a Buffer),
    Sorted(Sorted),
}

fn tiles(pass: &mut Pass, m: &Matrix, x: &Buffer, y: &Buffer, experts: &Buffer, counts: [usize; 3]) -> Result<()> {
    let (mut block, mut row) = (0, 0);
    for (kind, count) in BLOCKS.into_iter().zip(counts) {
        if count > 0 {
            kind.run(pass, m, [&x.at(row * m.inputs * FLOAT), &y.at(row * m.outputs * FLOAT)], Some(&experts.at(block * FLOAT)), count)?;
        }
        block += count;
        row += count * kind.rows;
    }
    Ok(())
}

fn experts(pass: &mut Pass, c: &Config, e: &Experts, units: &Units, [x, y]: [&Buffer; 2], chosen: Chosen, rows: usize) -> Result<()> {
    let picks = c.picks;
    let run = match &chosen {
        Chosen::Each(_) => rows * picks,
        Chosen::Sorted(sorted) => sorted.sources.len(),
    };
    let weights = pass.gpu.scratch("route_weights", rows * picks * FLOAT)?;
    let gate = pass.gpu.scratch("expert_gate", run * c.expert_width * FLOAT)?;
    let up = pass.gpu.scratch("expert_up", run * c.expert_width * FLOAT)?;
    let down = pass.gpu.scratch("expert_down", run * c.hidden * FLOAT)?;
    let shared_gate = pass.gpu.scratch("shared_gate", rows * c.shared_width * FLOAT)?;
    let shared_up = pass.gpu.scratch("shared_up", rows * c.shared_width * FLOAT)?;
    let shared_down = pass.gpu.scratch("shared_down", rows * c.hidden * FLOAT)?;
    let shared_weight = pass.gpu.scratch("shared_weight", rows * FLOAT)?;
    let joined = matches!(chosen, Chosen::Each(_)) && units.gate.packing == units.up.packing && units.gate.outputs.is_multiple_of(4);
    let mut places = None;
    let mut sorted_experts = None;
    match &chosen {
        Chosen::Each(chosen) => {
            let (g, u) = (&units.gate, &units.up);
            if joined {
                let shape = Shape { bits: g.packing.bits as u32, group: g.packing.group as u32, ..Shape::default() };
                let buffers = [&g.weight, &g.scales, &g.biases, &u.weight, &u.scales, &u.biases, x, *chosen, &gate];
                let parameters = [g.inputs as u32, g.outputs as u32, picks as u32];
                pass.groups(Call { kernel: "expert_units", shape, buffers: &buffers, parameters: &parameters, local: &[] }, [g.outputs.div_ceil(16), run, 1], 128)?;
            } else {
                multiply_experts(pass, g, x, &gate, run, Some(chosen), picks)?;
                multiply_experts(pass, u, x, &up, run, Some(chosen), picks)?;
            }
        }
        Chosen::Sorted(sorted) => {
            let most = rows * picks * 8 * FLOAT;
            let sources = pass.gpu.scratch("expert_sources", most)?;
            let experts = pass.gpu.scratch("expert_blocks", most / 8)?;
            let found = pass.gpu.scratch("expert_places", most / 8)?;
            sources.write(&sorted.sources);
            experts.write(&sorted.experts);
            found.write(&sorted.places);
            let inputs = pass.gpu.scratch("expert_inputs", run * c.hidden * FLOAT)?;
            pass.threads(call("pick_rows", &[x, &sources, &inputs], &[c.hidden as u32]), [c.hidden, run, 1])?;
            tiles(pass, &units.gate, &inputs, &gate, &experts, sorted.counts)?;
            tiles(pass, &units.up, &inputs, &up, &experts, sorted.counts)?;
            places = Some(found);
            sorted_experts = Some(experts);
        }
    }
    multiply(pass, &e.shared_gate, x, &shared_gate, rows)?;
    multiply(pass, &e.shared_up, x, &shared_up, rows)?;
    multiply(pass, &e.shared_weight, x, &shared_weight, rows)?;
    if !joined {
        pass.threads(call("gate_units", &[&gate, &up], &[]), [run * c.expert_width, 1, 1])?;
    }
    pass.threads(call("gate_units", &[&shared_gate, &shared_up], &[]), [rows * c.shared_width, 1, 1])?;
    match (&chosen, &sorted_experts) {
        (Chosen::Sorted(sorted), Some(experts)) => tiles(pass, &units.down, &gate, &down, experts, sorted.counts)?,
        (Chosen::Each(chosen), _) => multiply_experts(pass, &units.down, &gate, &down, run, Some(chosen), 1)?,
        (Chosen::Sorted(_), None) => unreachable!("sorted experts are written first"),
    }
    multiply(pass, &e.shared_down, &shared_gate, &shared_down, rows)?;
    let mut buffers = vec![&down, &weights, &shared_down, &shared_weight, y];
    buffers.extend(&places);
    pass.threads(
        Call {
            kernel: "blend_experts",
            shape: Shape { gather: places.is_some(), ..Shape::default() },
            buffers: &buffers,
            parameters: &[c.hidden as u32, picks as u32],
            local: &[],
        },
        [c.hidden, rows, 1])
}

impl Recall {
    fn look_up(&self, c: &Config, weights: &Weights, past: &[u32], tokens: &[u32]) -> Vec<f32> {
        let history: Vec<u32> = std::iter::repeat_n(c.separator, c.gram - 1).chain(past.iter().copied()).chain(tokens.iter().copied()).collect();
        let first = history.len() - tokens.len();
        let mut places = Vec::with_capacity(tokens.len() * self.sizes.len());
        for at in first..history.len() {
            let mut mixed = (history[at] as i64).wrapping_mul(self.multipliers[0]);
            let mut cut = false;
            for back in 1..c.gram {
                cut |= history[at - back] == c.separator;
                let token = if cut { c.separator } else { history[at - back] };
                mixed ^= (token as i64).wrapping_mul(self.multipliers[back]);
                for head in (back - 1) * c.gram_heads..back * c.gram_heads {
                    let mut row = (mixed.rem_euclid(self.sizes[head]) + self.offsets[head]) as usize;
                    let mut shard = 0;
                    while row >= self.shards[shard].count {
                        row -= self.shards[shard].count;
                        shard += 1;
                    }
                    self.shards[shard].expect(weights, row);
                    places.push((shard, row));
                }
            }
        }
        let mut found = vec![0.0; tokens.len() * c.recall_width];
        for ((shard, row), out) in places.into_iter().zip(found.chunks_exact_mut(self.shards[0].width)) {
            self.shards[shard].read(weights, row, self.scale, out);
        }
        found
    }

    fn encode(&self, pass: &mut Pass, c: &Config, found: &[f32], state: &Buffer, rows: usize, held: bool) -> Result<()> {
        let wide = c.hidden * c.streams;
        let kept = (c.recall_taps - 1) * c.gram;
        let embedded = pass.gpu.scratch("recalled", rows * c.recall_width * FLOAT)?;
        embedded.write(found);
        let keys = pass.gpu.scratch("recall_keys", rows * wide * FLOAT)?;
        let key_norms = pass.gpu.scratch("recall_key_norms", rows * wide * FLOAT)?;
        let values = pass.gpu.scratch("recall_values", rows * c.hidden * FLOAT)?;
        let queries = pass.gpu.scratch("recall_queries", rows * wide * FLOAT)?;
        let gated = pass.gpu.scratch("recall_gated", rows * wide * FLOAT)?;
        let joined = match self.kept.as_ref().filter(|_| held) {
            Some(joined) => joined.clone(),
            None => pass.gpu.scratch("recall_joined", (rows + kept) * wide * FLOAT)?,
        };
        let mixed = pass.gpu.scratch("recall_mixed", rows * wide * FLOAT)?;
        multiply(pass, &self.key, &embedded, &keys, rows)?;
        centered_norm(pass, c, &keys, &self.key_norm, &key_norms, rows)?;
        multiply(pass, &self.value, &embedded, &values, rows)?;
        centered_norm(pass, c, state, &self.query_norm, &queries, rows)?;
        pass.groups(call("recall", &[&key_norms, &queries, &values, &gated], &[c.hidden as u32, c.streams as u32]), [c.streams, rows, 1], 32)?;
        pass.threads(call("copy_floats", &[&self.recent, &joined], &[]), [kept * wide, 1, 1])?;
        centered_norm(pass, c, &gated, &self.conv_norm, &joined.at(kept * wide * FLOAT), rows)?;
        convolve(pass, &self.conv, &self.recent, &joined, &mixed, [wide, c.recall_taps, c.gram, rows])?;
        pass.threads(call("add_floats", &[&gated, state], &[]), [rows * wide, 1, 1])?;
        pass.threads(call("add_floats", &[&mixed, state], &[]), [rows * wide, 1, 1])
    }
}

struct Across<T>(T);

unsafe impl<T> Send for Across<T> {}
unsafe impl<T> Sync for Across<T> {}

struct Turns {
    passed: Mutex<(Vec<usize>, bool)>,
    moved: Condvar,
}

impl Turns {
    fn stop(&self) {
        self.passed.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.moved.notify_all();
    }
}

struct Turn<'a> {
    turns: &'a Turns,
    chunk: usize,
    layer: Cell<usize>,
}

impl Turn<'_> {
    fn wait(&self) -> Result<()> {
        let Some(before) = self.chunk.checked_sub(1) else { return Ok(()) };
        let passed = self.turns.passed.lock().unwrap_or_else(|e| e.into_inner());
        let passed = self.turns.moved.wait_while(passed, |(passed, stopped)| !*stopped && passed[before] <= self.layer.get()).unwrap_or_else(|e| e.into_inner());
        ensure!(!passed.1, "another part of the prompt could not be read");
        Ok(())
    }

    fn pass(&self) {
        self.turns.passed.lock().unwrap_or_else(|e| e.into_inner()).0[self.chunk] = self.layer.get() + 1;
        self.turns.moved.notify_all();
    }
}

struct Part<'a> {
    tokens: &'a [u32],
    recent: &'a [u32],
    past: usize,
    scored: usize,
    held: bool,
    learns: bool,
}

struct View<'a> {
    config: &'a Config,
    weights: &'a Weights,
    embedding: &'a Rows,
    pictures: &'a HashMap<u32, PictureToken>,
    places: &'a [[u32; 3]],
    layers: &'a [Layer],
    last_hyper: &'a Hyper,
    head: &'a Matrix,
    draft: Option<&'a Draft>,
    loops: Option<&'a Loops>,
}

macro_rules! view {
    ($model:ident) => {
        View {
            config: &$model.config,
            weights: &$model.weights,
            embedding: &$model.embedding,
            pictures: &$model.pictures,
            places: &$model.places,
            layers: &$model.layers,
            last_hyper: &$model.last_hyper,
            head: &$model.head,
            draft: $model.draft.as_ref(),
            loops: $model.loops.as_ref(),
        }
    };
}

impl View<'_> {
    fn run(&self, gpu: &mut Gpu, part: &Part, mut paged: Option<&mut Paged>, turn: Option<&Turn>) -> Result<[Buffer; 2]> {
        let c = self.config;
        let Part { tokens, past, scored, held, .. } = *part;
        let rows = tokens.len();
        let picture = c.vision.as_ref().map(|v| v.token);
        let plain = |token: u32| if token & PICTURED == 0 { token } else { picture.unwrap_or(token) };
        let wide = c.hidden * c.streams;
        let mut start = vec![0.0f32; rows * wide];
        for (token, row) in tokens.iter().zip(start.chunks_exact_mut(wide)) {
            let (first, others) = row.split_at_mut(c.hidden);
            match self.pictures.get(token) {
                Some(picture) => first.copy_from_slice(&picture.seen),
                None => self.embedding.read(self.weights, *token as usize, 1.0, first),
            }
            others.chunks_exact_mut(c.hidden).for_each(|stream| stream.copy_from_slice(first));
        }
        let recent: Vec<u32> = part.recent.iter().map(|t| plain(*t)).collect();
        let read: Vec<u32> = tokens.iter().map(|t| plain(*t)).collect();
        let recalled: Vec<_> = self.layers.iter()
            .map(|layer| layer.recall.as_ref().map(|r| r.look_up(c, self.weights, &recent, &read)))
            .collect();

        let mut pass = gpu.pass()?;
        let state = pass.gpu.scratch("state", rows * wide * FLOAT)?;
        state.write(&start);
        let blocks = past / c.index_ratio..(past + rows) / c.index_ratio;
        let places = Places {
            rows: pass.gpu.scratch("places", rows * 3 * FLOAT)?,
            blocks: pass.gpu.scratch("block_places", blocks.len() * 3 * FLOAT)?,
        };
        places.rows.write(&self.places[past..past + rows]);
        places.blocks.write(&block_places(self.places, c.index_ratio, blocks));
        let mixed = pass.gpu.scratch("mixed", rows * c.hidden * FLOAT)?;
        let branch = pass.gpu.scratch("branch", rows * c.hidden * FLOAT)?;
        let picked = rows * c.picks;
        let chosen = pass.gpu.scratch("chosen", self.layers.len() * picked * FLOAT)?;
        let picks_of_all = chosen.clone();
        let features = match self.draft {
            Some(draft) => Some(pass.gpu.scratch("features", rows * c.hidden * draft.sources.len() * FLOAT)?),
            None => None,
        };
        let mut write: Option<Write> = None;
        for (i, (layer, recalled)) in self.layers.iter().zip(&recalled).enumerate() {
            if let Some(turn) = turn {
                turn.layer.set(i);
                if layer.recall.is_some() {
                    turn.wait()?;
                }
            }
            if let (Some(recall), Some(found)) = (&layer.recall, recalled) {
                if let Some(write) = write.take() {
                    hyper_write(&mut pass, c, &state, &write, rows)?;
                }
                recall.encode(&mut pass, c, found, &state, rows, held)?;
            }
            if let Some(loops) = self.loops {
                let starts = layer.at == loops.first;
                let blends = layer.turn > 0 && loops.blends(layer.at);
                if starts || blends {
                    if let Some(write) = write.take() {
                        hyper_write(&mut pass, c, &state, &write, rows)?;
                    }
                }
                match layer.turn {
                    0 if starts => loops.leave(&mut pass, c, &state, rows)?,
                    turn if starts => loops.enter(&mut pass, c, &state, turn, rows)?,
                    _ => {}
                }
                if blends {
                    loops.blend(&mut pass, c, &state, layer.at, layer.turn, rows)?;
                }
            }
            let weights = hyper_read(&mut pass, c, &layer.mixer_hyper, &state, &mixed, rows, write.take())?;
            match &layer.mixer {
                Mixer::Linear(l) => linear(&mut pass, c, l, &mixed, &branch, rows, held, turn)?,
                Mixer::Attention(a) => attention(&mut pass, c, a, [&mixed, &branch], &places, past, rows, turn)?,
            }
            if let (Some(draft), Some(features)) = (self.draft, &features) {
                for at in draft.sources.iter().enumerate().filter(|(_, source)| **source == layer.at).map(|(at, _)| at) {
                    let stride = (c.hidden * draft.sources.len()) as u32;
                    pass.threads(call("copy_columns", &[&mixed, &features.at(at * c.hidden * FLOAT)], &[c.hidden as u32, stride]), [c.hidden, rows, 1])?;
                }
            }
            let first = Write { branch: branch.clone(), weights: weights.context("this connection does not write")? };
            let weights = hyper_read(&mut pass, c, &layer.experts_hyper, &state, &mixed, rows, Some(first))?;
            let picks = chosen.at(i * picked * FLOAT);
            route(&mut pass, c, &layer.experts, &mixed, &picks, rows)?;
            let (units, slots) = match (&layer.experts.units, paged.as_deref_mut()) {
                (Some(units), _) if rows < SORTED_FROM || !units.tiled() => (units, None),
                (Some(units), _) => {
                    pass.finish()?;
                    let found = picks.read::<u32>(picked);
                    pass = gpu.pass()?;
                    (units, Some(found))
                }
                (None, Some(paged)) => {
                    pass.finish()?;
                    let slots = paged.pool.admit(self.weights, layer.at, &picks.read::<u32>(picked), rows >= SORTED_FROM)?;
                    pass = gpu.pass()?;
                    (&paged.units, Some(slots))
                }
                (None, None) => unreachable!("experts are mapped or paged"),
            };
            let held_slots;
            let chosen = match &slots {
                None => Chosen::Each(&picks),
                Some(slots) if rows >= SORTED_FROM && units.tiled() => Chosen::Sorted(Sorted::new(slots, c.picks)),
                Some(slots) => {
                    held_slots = pass.gpu.scratch("slots", picked * FLOAT)?;
                    held_slots.write(slots);
                    Chosen::Each(&held_slots)
                }
            };
            experts(&mut pass, c, &layer.experts, units, [&mixed, &branch], chosen, rows)?;
            write = Some(Write { branch: branch.clone(), weights: weights.context("this connection does not write")? });
            if i % STARTED_EVERY == 0 {
                pass.start()?;
            }
        }
        let logits = pass.gpu.scratch("logits", scored.max(8) * c.vocabulary * FLOAT)?;
        let skipped = rows - scored;
        let last = write.take().map(|w| Write { branch: w.branch.at(skipped * c.hidden * FLOAT), weights: w.weights.at(skipped * c.streams * FLOAT) });
        if scored > 0 {
            hyper_read(&mut pass, c, self.last_hyper, &state.at(skipped * wide * FLOAT), &mixed, scored, last)?;
            multiply(&mut pass, self.head, &mixed, &logits, scored)?;
        }
        if let (Some(draft), Some(features), false) = (self.draft, &features, !part.learns) {
            draft.learn(&mut pass, features, &places.rows, past, rows)?;
        }
        pass.finish()?;
        Ok([logits, picks_of_all])
    }
}

impl Model {
    pub fn open(folder: &Path, options: &Options) -> Result<Self> {
        let (context, expert_memory) = (options.context, options.expert_memory);
        let config = Config::open(folder)?;
        ensure!(context > 0 && context <= config.longest, "the context must be 1 to {} tokens", config.longest);
        ensure!((1..=MOST_SLOTS).contains(&options.slots), "the slots must be 1 to {MOST_SLOTS}");
        ensure!(options.slots == 1 || options.profiles.is_none(), "expert profiles work with 1 slot");
        let mut weights = Weights::open(folder)?;
        if let Some(experts) = &options.experts {
            weights.replace(experts)?;
        }
        let gpu = Gpu::new()?;
        let limit = match options.memory {
            Some(limit) => limit,
            None => Gpu::physical()? / 100 * SHARE_OF_MEMORY,
        }.min(gpu.most());
        let target = Target { hidden: config.hidden, vocabulary: config.vocabulary, layers: config.linear_layers.len(), context: context.min(ROOM) };
        let draft = options.draft.as_ref().map(|folder| Draft::open(folder, &gpu, &target)).transpose()?;
        let loader = Loader { gpu: &gpu, weights: &weights, config: &config, block: draft.as_ref().map(|_| CHECKED) };
        let mut layers = (0..config.linear_layers.len())
            .map(|i| {
                let name = format!("{ROOT}.layers.{i}");
                Ok(Layer {
                    at: i,
                    turn: 0,
                    recall: if config.recall_layers.contains(&i) { Some(loader.recall(&format!("{name}.ple"))?) } else { None },
                    mixer_hyper: loader.hyper(&format!("{name}.attn_hyper_connection"), true)?,
                    mixer: if config.linear_layers[i] {
                        Mixer::Linear(Box::new(loader.linear(&format!("{name}.linear_attn"))?))
                    } else {
                        Mixer::Attention(Box::new(loader.attention(&format!("{name}.self_attn"), context.min(ROOM))?))
                    },
                    experts_hyper: loader.hyper(&format!("{name}.mlp_hyper_connection"), true)?,
                    experts: loader.experts(&format!("{name}.mlp"), expert_memory.is_none())?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(options.neural.is_none() || expert_memory.is_none(), "the Neural Engine reads with every expert in memory");
        if let Some(folder) = &options.neural {
            let opened: Vec<Result<Across<Plates>>> = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..layers.len()).map(|i| {
                    let config = &config;
                    scope.spawn(move || Plates::open(folder, config, i).map(Across))
                }).collect();
                workers.into_iter().map(|w| w.join().unwrap_or_else(|_| Err(anyhow::anyhow!("a Neural Engine file could not be opened")))).collect()
            });
            for (layer, opened) in layers.iter_mut().zip(opened) {
                let Across(plates) = opened?;
                let plates = Some(Arc::new(plates));
                match &mut layer.mixer {
                    Mixer::Linear(linear) => linear.plates = plates,
                    Mixer::Attention(attention) => attention.plates = plates,
                }
            }
        }
        let loops = options.loops.as_ref().map(|folder| Loops::open(folder, &gpu, &config)).transpose()?;
        if let Some(loops) = &loops {
            let more = (1..loops.passes)
                .flat_map(|turn| (loops.first..loops.end).map(move |at| (turn, at)))
                .map(|(turn, at)| loader.again(&layers[at], turn))
                .collect::<Result<Vec<_>>>()?;
            layers.splice(loops.end..loops.end, more);
        }
        let lanes = if options.neural.is_some() { (0..LANES).map(|_| gpu.beside()).collect::<Result<Vec<_>>>()? } else { Vec::new() };
        let last_hyper = loader.hyper(&format!("{ROOT}.hyper_connection_mixer"), false)?;
        let head = loader.matrix("language_model.lm_head", config.hidden, config.vocabulary)?;
        let embedding = Rows::open(&weights, &format!("{ROOT}.embed_tokens"), config.hidden)?;
        ensure!(embedding.count == config.vocabulary, "the embedding does not cover the vocabulary");
        let paged = expert_memory.map(|budget| loader.paged(budget)).transpose()?;
        let shelf = options.sessions.as_ref()
            .map(|s| {
                let looped = options.loops.iter().map(|l| format!("|{}", l.display())).collect::<String>();
                Shelf::open(&s.folder, s.space, format!("2|{}|{:?}|{:?}{looped}", folder.display(), options.experts, options.draft))
            })
            .transpose()?;
        let tower = config.vision.as_ref().filter(|_| weights.has("vision_tower.pos_embed.weight"))
            .map(|vision| Tower::open(&weights, &gpu, vision)).transpose()?;
        let usage = vec![0; config.linear_layers.len() * config.experts];
        let mut model = Self { config, gpu, lanes, weights, embedding, layers, last_hyper, head, context, room: context.min(ROOM), tokens: Vec::new(), places: Vec::new(), pictures: HashMap::new(), tower, usage, paged, draft, loops, held: 0, copier: Copier::default(), steps: Default::default(), copied: false, pace: Pace::default(), later: 0, marks: Vec::new(), shelf, seat: 0, parked: (0..options.slots).map(|_| None).collect(), fresh: Vec::new(), neural: Neural::default(), limit };
        model.fresh = model.moving().iter().map(|b| b.size()).collect();
        model.clear_state();
        Ok(model)
    }

    fn clear_state(&self) {
        for layer in &self.layers {
            if let Some(recall) = &layer.recall {
                recall.recent.clear();
            }
            if let Mixer::Linear(linear) = &layer.mixer {
                linear.recent.clear();
                linear.memory.clear();
            }
        }
    }

    fn moving(&mut self) -> Vec<&mut Buffer> {
        let mut found = Vec::new();
        for layer in &mut self.layers {
            found.extend(layer.recall.as_mut().map(|r| &mut r.recent));
            match &mut layer.mixer {
                Mixer::Linear(l) => found.extend([&mut l.recent, &mut l.memory]),
                Mixer::Attention(a) => found.extend([&mut a.keys, &mut a.values, &mut a.index_keys, &mut a.index_blocks]),
            }
        }
        found.extend(self.draft.iter_mut().flat_map(Draft::moving));
        found
    }

    fn swap(&mut self, seat: &mut Seat) {
        for (here, there) in self.moving().into_iter().zip(&mut seat.buffers) {
            std::mem::swap(here, there);
        }
        if let Some(draft) = &mut self.draft {
            std::mem::swap(&mut draft.base, &mut seat.drafted);
        }
        std::mem::swap(&mut self.room, &mut seat.room);
        std::mem::swap(&mut self.tokens, &mut seat.tokens);
        std::mem::swap(&mut self.places, &mut seat.places);
        std::mem::swap(&mut self.copier, &mut seat.copier);
        std::mem::swap(&mut self.pace, &mut seat.pace);
        std::mem::swap(&mut self.marks, &mut seat.marks);
    }

    pub fn sit(&mut self, seat: usize) -> Result<()> {
        if seat == self.seat {
            return Ok(());
        }
        ensure!(self.held == 0, "a step is not finished");
        let opened = self.parked[seat].is_some();
        let mut other = match self.parked[seat].take() {
            Some(other) => other,
            None => Seat {
                buffers: self.fresh.iter().map(|size| self.gpu.buffer(*size)).collect::<Result<_>>()?,
                drafted: 0,
                room: self.context.min(ROOM),
                tokens: Vec::new(),
                places: Vec::new(),
                copier: Copier::default(),
                pace: Pace::default(),
                marks: Vec::new(),
            },
        };
        self.swap(&mut other);
        self.parked[self.seat] = Some(other);
        self.seat = seat;
        if !opened {
            self.clear_state();
        }
        Ok(())
    }

    pub fn leave(&mut self, seat: usize) -> Result<()> {
        if seat == self.seat {
            self.store()?;
            return self.shrink();
        }
        if let Some(mut other) = self.parked[seat].take() {
            self.gpu.wait()?;
            self.swap(&mut other);
            let stored = self.store();
            self.swap(&mut other);
            other.buffers.iter().for_each(|b| self.gpu.forget(b));
            stored?;
        }
        Ok(())
    }

    fn shrink(&mut self) -> Result<()> {
        self.reset();
        let sizes = self.fresh.clone();
        for (at, size) in sizes.into_iter().enumerate() {
            if self.moving()[at].size() > size {
                let made = self.gpu.buffer(size)?;
                let old = std::mem::replace(self.moving().swap_remove(at), made);
                self.gpu.forget(&old);
            }
        }
        self.room = self.context.min(ROOM);
        Ok(())
    }

    pub fn give_up(&mut self) -> Result<()> {
        let stored = self.gpu.wait().or_else(|_| self.gpu.wait()).and_then(|_| self.store());
        self.shrink()?;
        stored
    }

    pub fn store_all(&mut self) -> Result<()> {
        self.store()?;
        let here = self.seat;
        (0..self.parked.len()).filter(|seat| *seat != here).try_for_each(|seat| self.leave(seat))
    }

    pub fn memory(&self) -> [usize; 2] {
        [self.gpu.used(), self.limit]
    }

    pub fn slots(&self) -> usize {
        self.parked.len()
    }

    fn seated(&self, seat: usize) -> Option<(&[u32], &[Mark])> {
        if seat == self.seat {
            return Some((&self.tokens, &self.marks));
        }
        self.parked[seat].as_ref().map(|s| (&s.tokens[..], &s.marks[..]))
    }

    pub fn is_open(&self, seat: usize) -> bool {
        self.seated(seat).is_some()
    }

    pub fn length(&self, seat: usize) -> usize {
        self.seated(seat).map_or(0, |(tokens, _)| tokens.len())
    }

    pub fn reach(&self, seat: usize, prompt: &[u32]) -> usize {
        let Some((tokens, marks)) = self.seated(seat) else { return 0 };
        let same = shared(tokens, prompt);
        if same == tokens.len() && same < prompt.len() {
            return same;
        }
        marks.iter().rev().find(|m| m.at <= same && m.at < prompt.len()).map_or(0, |m| m.at)
    }

    pub fn changed_at(&self, seat: usize, prompt: &[u32]) -> Option<usize> {
        let (tokens, _) = self.seated(seat)?;
        if tokens.len() < 8 * SAMPLE {
            return None;
        }
        let found = [5, 7, 9].into_iter().filter(|tenth| {
            let at = tokens.len() / 10 * tenth;
            prompt.windows(SAMPLE).any(|window| window == &tokens[at..at + SAMPLE])
        }).count();
        (found >= 2).then(|| shared(tokens, prompt))
    }

    fn each(&self) -> usize {
        self.grown().iter().map(|(_, each)| each).sum()
    }

    fn wider(&self, room: usize, tokens: usize) -> usize {
        if tokens <= room {
            return room;
        }
        tokens.max(room + (room / 2).min(GROWN)).next_multiple_of(ROOM).min(self.context.max(tokens))
    }

    pub fn needs(&self, seat: usize, tokens: usize) -> usize {
        let held = match seat {
            seat if seat == self.seat => self.room,
            seat => self.parked[seat].as_ref().map_or(self.context.min(ROOM), |s| s.room),
        };
        let start = if self.is_open(seat) { 0 } else { self.fresh.iter().sum() };
        self.gpu.used() + start + (self.wider(held, tokens) - held) * self.each()
    }

    pub fn fits(&self, seat: usize, tokens: usize) -> bool {
        self.needs(seat, tokens) + SPARE <= self.limit
    }

    pub fn holds(&self, seat: usize, tokens: usize) -> Result<()> {
        let (needed, most) = (self.needs(seat, tokens), self.gpu.most());
        ensure!(needed <= most, "this conversation of {tokens} tokens needs {:.1} GB and this Mac's GPU can use {:.1} GB", needed as f64 / 1e9, most as f64 / 1e9);
        Ok(())
    }

    fn running(&self) -> Vec<Buffer> {
        self.layers.iter()
            .flat_map(|layer| {
                let recall = layer.recall.as_ref().map(|r| r.recent.clone());
                let linear = match &layer.mixer {
                    Mixer::Linear(l) => vec![l.recent.clone(), l.memory.clone()],
                    Mixer::Attention(_) => Vec::new(),
                };
                recall.into_iter().chain(linear)
            })
            .collect()
    }

    fn parts(&self, at: usize) -> Vec<(Buffer, usize)> {
        let (ratio, index) = (self.config.index_ratio, self.config.index_width * FLOAT);
        let mut parts: Vec<(Buffer, usize)> = self.running().into_iter().map(|b| { let size = b.size(); (b, size) }).collect();
        for layer in &self.layers {
            if let Mixer::Attention(a) = &layer.mixer {
                parts.push((a.index_keys.at(at / ratio * ratio % RING * index), ratio * index));
            }
        }
        parts.extend(self.draft.iter().flat_map(|d| d.recent(at)));
        parts
    }

    fn make_room(&mut self, tokens: usize) -> Result<()> {
        if tokens <= self.room {
            return Ok(());
        }
        self.holds(self.seat, tokens)?;
        let room = self.wider(self.room, tokens);
        let held = self.tokens.len();
        let (cached, index) = (self.config.key_heads * self.config.head_width * 2, self.config.index_width * FLOAT);
        let ratio = self.config.index_ratio;
        for layer in &mut self.layers {
            if let Mixer::Attention(a) = &mut layer.mixer {
                for (buffer, each) in [(&mut a.keys, cached), (&mut a.values, cached)] {
                    self.gpu.grow(buffer, held * each, room * each)?;
                }
                self.gpu.grow(&mut a.index_blocks, held.div_ceil(ratio) * index, room.div_ceil(ratio) * index)?;
            }
        }
        self.room = room;
        Ok(())
    }

    fn grown(&self) -> Vec<(Buffer, usize)> {
        let cached = self.config.key_heads * self.config.head_width * 2;
        let index = self.config.index_width * FLOAT;
        let mut grown = Vec::new();
        for layer in &self.layers {
            if let Mixer::Attention(a) = &layer.mixer {
                grown.extend([(a.keys.clone(), cached), (a.values.clone(), cached), (a.index_blocks.clone(), index / self.config.index_ratio)]);
            }
        }
        grown
    }

    pub fn mark(&mut self) {
        let at = self.tokens.len();
        if self.marks.last().is_some_and(|m| m.at == at) {
            return;
        }
        self.gpu.rest();
        if self.marks.len() == MARKS {
            self.marks.remove(1);
        }
        let parts = self.parts(at).iter().map(|(b, size)| b.bytes(*size).to_vec()).collect();
        self.marks.push(Mark { at, parts });
    }

    fn return_to(&mut self, mark: usize) {
        self.marks.truncate(mark + 1);
        if let Some(draft) = &mut self.draft {
            draft.base = draft.first(self.marks[mark].at);
        }
        let mark = &self.marks[mark];
        for ((buffer, _), part) in self.parts(mark.at).iter().zip(&mark.parts) {
            buffer.write(part);
        }
        self.tokens.truncate(mark.at);
        self.places.truncate(mark.at);
        self.copier.clear();
    }

    pub fn store(&self) -> Result<()> {
        self.gpu.wait()?;
        let latest = self.marks.last().map_or(0, |mark| mark.at);
        let kept = self.marks.iter().rev().nth(1).filter(|mark| mark.at > 0 && latest - mark.at <= NEAR).or(self.marks.last());
        if let (Some(shelf), Some(kept)) = (&self.shelf, kept) {
            shelf.save(&self.tokens, kept, &self.grown())?;
        }
        Ok(())
    }

    pub fn resume(&mut self, prompt: &[u32]) -> Result<usize> {
        self.gpu.wait()?;
        let same = shared(&self.tokens, prompt);
        if same == self.tokens.len() && same < prompt.len() && same > 0 {
            return Ok(same);
        }
        let near = self.marks.iter().rposition(|m| m.at <= same && m.at < prompt.len());
        let reach = near.map_or(0, |i| self.marks[i].at);
        let stored = self.shelf.as_ref().map(|s| s.find(prompt, reach)).transpose()?.flatten();
        if self.marks.last().is_some_and(|last| last.at > same) {
            self.store()?;
        }
        if let Some(stored) = stored {
            self.make_room(stored.tokens.len())?;
            if let Some(draft) = &mut self.draft {
                draft.base = draft.first(stored.tokens.len());
            }
            let sizes: Vec<usize> = self.parts(stored.tokens.len()).iter().map(|(_, size)| *size).collect();
            let mark = stored.load(&sizes, &self.grown())?;
            self.tokens.clone_from(&stored.tokens);
            self.places = self.place_all(&stored.tokens);
            self.marks = vec![mark];
            self.return_to(0);
        } else if let Some(near) = near {
            self.return_to(near);
        } else {
            self.reset();
        }
        Ok(self.tokens.len())
    }

    pub fn reset(&mut self) {
        self.gpu.rest();
        self.marks.clear();
        self.held = 0;
        if let Some(draft) = &mut self.draft {
            draft.base = 0;
        }
        self.clear_state();
        self.tokens.clear();
        self.places.clear();
        self.copier.clear();
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn expert_usage(&self, layer: usize) -> &[u64] {
        &self.usage[layer * self.config.experts..(layer + 1) * self.config.experts]
    }

    pub fn expect_more(&mut self, tokens: usize) {
        self.later = tokens;
    }

    pub fn chunk(&self) -> usize {
        CHUNK
    }

    pub fn grain(&self) -> usize {
        if self.lanes.is_empty() { CHUNK } else { neural::ROWS }
    }

    pub fn stride(&self) -> usize {
        if self.lanes.is_empty() { CHUNK } else { STRIDE * CHUNK }
    }

    pub fn usage(&self) -> &[u64] {
        &self.usage
    }

    pub fn prepare(&mut self, usage: &[u64]) -> Result<usize> {
        match &mut self.paged {
            Some(paged) => paged.pool.prepare(&self.weights, usage),
            None => Ok(0),
        }
    }

    pub fn neural(&self) -> Option<Neural> {
        (!self.lanes.is_empty()).then_some(self.neural)
    }

    pub fn traffic(&self) -> Option<Traffic> {
        self.paged.as_ref().map(|p| p.pool.traffic)
    }

    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "there are no tokens to read");
        let vocabulary = self.config.vocabulary;
        let (chunk, last) = (self.chunk(), self.later);
        let whole = tokens.len() / neural::ROWS * neural::ROWS;
        let together = if self.lanes.is_empty() || whole < 2 * neural::ROWS { 0 } else { whole };
        let mut logits = Vec::new();
        if together > 0 {
            self.later = last + tokens.len() - together;
            logits = self.stream(&tokens[..together])?.read(vocabulary);
        }
        let rest = &tokens[together..];
        for (i, part) in rest.chunks(chunk).enumerate() {
            self.later = last + rest.len().saturating_sub((i + 1) * chunk);
            logits = self.step(part, 1, false)?.read(vocabulary);
        }
        self.later = 0;
        Ok(logits)
    }

    pub fn feed_scored(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut logits = Vec::new();
        for chunk in tokens.chunks(self.chunk()) {
            let scored = chunk.len() * self.config.vocabulary;
            logits.extend_from_slice(self.step(chunk, chunk.len(), false)?.floats(scored));
        }
        Ok(logits)
    }

    pub fn sees(&self) -> bool {
        self.tower.is_some()
    }

    fn picture_key(key: u64, at: usize) -> u32 {
        let mixed = (key ^ (at as u64).wrapping_mul(0x9E3779B97F4A7C15)).wrapping_mul(0xBF58476D1CE4E5B9);
        PICTURED | (mixed >> 33) as u32
    }

    pub fn picture_tokens(&mut self, picture: &Picture) -> Result<Vec<u32>> {
        let tower = self.tower.as_ref().context("this model cannot see pictures")?;
        let vision = self.config.vision.as_ref().context("this model cannot see pictures")?;
        let (rows, columns) = (picture.rows / vision.merge, picture.columns / vision.merge);
        let keys: Vec<u32> = (0..rows * columns).map(|at| Self::picture_key(picture.key, at)).collect();
        if !keys.iter().all(|key| self.pictures.contains_key(key)) {
            let seen = tower.see(&mut self.gpu, &picture.patches, picture.rows, picture.columns)?;
            ensure!(vision.out == self.config.hidden, "the vision tower is for a different model");
            for (at, (key, seen)) in keys.iter().zip(seen.chunks_exact(vision.out)).enumerate() {
                self.pictures.insert(*key, PictureToken {
                    row: (at / columns) as u32,
                    column: (at % columns) as u32,
                    last: (at + 1 == keys.len()).then_some(rows.max(columns) as u32),
                    seen: seen.to_vec(),
                });
            }
        }
        Ok(keys)
    }

    pub fn reserve(&mut self, tokens: usize) -> Result<()> {
        self.make_room(tokens.min(self.context))
    }

    pub fn is_short(&self, seat: usize) -> bool {
        let room = if seat == self.seat { self.room } else { self.parked[seat].as_ref().map_or(0, |s| s.room) };
        self.length(seat) + 2 * CHECKED > room && room < self.context
    }

    pub fn room(&self) -> usize {
        self.room
    }

    pub fn seat(&self) -> usize {
        self.seat
    }

    pub fn forget_pictures(&mut self, prompt: &[u32]) {
        let used: std::collections::HashSet<u32> = prompt.iter().chain(&self.tokens).chain(self.parked.iter().flatten().flat_map(|s| &s.tokens)).copied().filter(|t| t & PICTURED != 0).collect();
        self.pictures.retain(|key, _| used.contains(key));
    }

    fn place(&self, before: Option<(u32, [u32; 3])>, token: u32) -> [u32; 3] {
        let base = match before {
            None => 0,
            Some((token, place)) => match self.pictures.get(&token) {
                Some(picture) => place[0] + picture.last.unwrap_or(0),
                None => place[0] + 1,
            },
        };
        self.pictures.get(&token).map_or([base; 3], |picture| [base, base + picture.row, base + picture.column])
    }

    fn place_all(&self, tokens: &[u32]) -> Vec<[u32; 3]> {
        let mut before = None;
        tokens.iter().map(|token| {
            let place = self.place(before, *token);
            before = Some((*token, place));
            place
        }).collect()
    }

    pub fn drafts(&self) -> bool {
        self.draft.is_some()
    }

    pub fn steps(&self) -> [Steps; 2] {
        self.steps
    }

    pub fn guess(&mut self, anchor: u32, most: usize) -> Result<Vec<u32>> {
        self.pace.arrive(self.tokens.len());
        let most = most.min(CHECKED - 1).min(self.context.saturating_sub(self.tokens.len() + 1));
        let copied = self.copier.guess(&self.tokens, anchor, most);
        let block = self.draft.as_ref().context("there is no draft model")?.block;
        let drafts = copied.len() + 1 < block;
        let mut guess = if drafts {
            let proposed = self.propose(anchor)?;
            let likely = self.pace.worthwhile(self.tokens.len(), &proposed);
            proposed[..likely].iter().map(|(token, _)| *token).collect()
        } else {
            copied
        };
        if let Some(pictured) = guess.iter().position(|token| token & PICTURED != 0) {
            guess.truncate(pictured);
        }
        guess.truncate(most);
        self.copied = !drafts;
        let steps = &mut self.steps[usize::from(self.copied)];
        steps.taken += 1;
        steps.guessed += guess.len();
        Ok(guess)
    }

    pub fn propose(&mut self, anchor: u32) -> Result<Vec<(u32, f32)>> {
        let rows = self.draft.as_ref().context("there is no draft model")?.block;
        let past = self.tokens.len();
        if past + rows > self.context {
            return Ok(Vec::new());
        }
        self.make_room(past + rows)?;
        if self.draft.as_ref().is_some_and(|d| d.is_full(past + rows)) {
            self.gpu.wait()?;
        }
        if let Some(draft) = &mut self.draft {
            draft.make_room(past, past + rows);
        }
        let c = &self.config;
        let draft = self.draft.as_ref().context("there is no draft model")?;
        let mut start = vec![0.0f32; rows * c.hidden];
        for (i, row) in start.chunks_exact_mut(c.hidden).enumerate() {
            self.embedding.read(&self.weights, if i == 0 { anchor } else { draft.mask } as usize, 1.0, row);
        }
        let place = self.place(self.tokens.last().copied().zip(self.places.last().copied()), anchor)[0];
        let mut pass = self.gpu.pass()?;
        let state = pass.gpu.scratch("draft_state", rows * c.hidden * FLOAT)?;
        state.write(&start);
        let places = pass.gpu.scratch("draft_places", rows * 3 * FLOAT)?;
        places.write(&(0..rows as u32).map(|at| [place + at; 3]).collect::<Vec<_>>());
        let [hidden, states] = draft.think(&mut pass, &state, &places, past)?;
        let logits = pass.gpu.scratch("draft_logits", rows * c.vocabulary * FLOAT)?;
        multiply(&mut pass, &self.head, &hidden, &logits, rows)?;
        pass.finish()?;
        let rank = draft.rank();
        draft.choose(anchor, logits.at(c.vocabulary * FLOAT).floats((rows - 1) * c.vocabulary), states.at(rank * FLOAT).floats((rows - 1) * rank), c.vocabulary)
    }

    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self.check(tokens)?.floats(tokens.len() * self.config.vocabulary).to_vec())
    }

    pub fn check(&mut self, tokens: &[u32]) -> Result<Buffer> {
        ensure!(self.draft.is_some(), "there is no draft model");
        ensure!(!tokens.is_empty() && tokens.len() <= CHECKED, "{} tokens cannot be verified at once", tokens.len());
        let logits = self.step(tokens, tokens.len(), true)?;
        self.held = tokens.len();
        Ok(logits)
    }

    pub fn keep(&mut self, rows: usize) -> Result<()> {
        let held = std::mem::take(&mut self.held);
        ensure!(rows > 0 && rows <= held, "{rows} of {held} tokens cannot be kept");
        let c = &self.config;
        let past = self.tokens.len() - held;
        let mut pass = self.gpu.pass()?;
        if rows < held {
            for layer in &self.layers {
                if let Some(recall) = &layer.recall {
                    let joined = recall.kept.as_ref().context("nothing was held")?;
                    let wide = c.hidden * c.streams;
                    pass.threads(call("copy_floats", &[&joined.at(rows * wide * FLOAT), &recall.recent], &[]), [(c.recall_taps - 1) * c.gram * wide, 1, 1])?;
                }
                if let Mixer::Linear(l) = &layer.mixer {
                    let k = l.kept.as_ref().context("nothing was held")?;
                    let channels = l.qkv.outputs;
                    let size = c.linear_value_heads * c.linear_value_width;
                    let read = pass.gpu.scratch("read", rows * size * FLOAT)?;
                    pass.threads(call("copy_floats", &[&k.joined.at(rows * channels * FLOAT), &l.recent], &[]), [(c.linear_taps - 1) * channels, 1, 1])?;
                    pass.threads(call("copy_floats", &[&k.memory, &l.memory], &[]), [size * c.linear_key_width, 1, 1])?;
                    remember(&mut pass, c, l, [&k.qkv, &k.decay, &k.write], &read, rows)?;
                }
            }
        }
        if let Some(draft) = &self.draft {
            let features = pass.gpu.scratch("features", rows * c.hidden * draft.sources.len() * FLOAT)?;
            let places = pass.gpu.scratch("places", rows * 3 * FLOAT)?;
            draft.learn(&mut pass, &features, &places, past, rows)?;
        }
        pass.leave()?;
        self.tokens.truncate(past + rows);
        self.places.truncate(past + rows);
        self.steps[usize::from(self.copied)].accepted += rows - 1;
        Ok(())
    }

    fn arrive(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(self.held == 0, "held tokens must be kept first");
        self.gpu.wait()?;
        let past = self.tokens.len();
        ensure!(past + tokens.len() <= self.context, "the context of {} tokens is full", self.context);
        ensure!(tokens.iter().all(|t| if t & PICTURED == 0 { (*t as usize) < self.config.vocabulary } else { self.pictures.contains_key(t) }),
            "a token is outside the vocabulary");
        self.make_room(past + tokens.len().max(CHECKED))?;
        if let Some(draft) = &mut self.draft {
            draft.make_room(past, past + tokens.len().max(CHECKED));
        }
        for token in tokens {
            let before = self.places.len().checked_sub(1).map(|at| (if at < past { self.tokens[at] } else { tokens[at - past] }, self.places[at]));
            let place = self.place(before, *token);
            self.places.push(place);
        }
        Ok(())
    }

    fn step(&mut self, tokens: &[u32], scored: usize, held: bool) -> Result<Buffer> {
        self.arrive(tokens)?;
        let (rows, past) = (tokens.len(), self.tokens.len());
        let learns = !held && self.later < self.draft.as_ref().map_or(0, Draft::window);
        let recent = self.tokens[past.saturating_sub(self.config.gram - 1)..].to_vec();
        let part = Part { tokens, recent: &recent, past, scored, held, learns };
        let view = view!(self);
        let [logits, chosen] = view.run(&mut self.gpu, &part, self.paged.as_mut(), None)?;
        if rows < SORTED_FROM {
            let picked = rows * self.config.picks;
            for (i, expert) in chosen.read::<u32>(self.layers.len() * picked).into_iter().enumerate() {
                self.usage[self.layers[i / picked].at * self.config.experts + expert as usize] += 1;
            }
        }
        self.tokens.extend_from_slice(tokens);
        Ok(logits)
    }

    fn stream(&mut self, tokens: &[u32]) -> Result<Buffer> {
        let began = Instant::now();
        self.arrive(tokens)?;
        let (past, gram) = (self.tokens.len(), self.config.gram);
        let size = if tokens.len() < LARGE_FROM { neural::ROWS } else { CHUNK };
        let parts: Vec<(usize, usize)> = tokens.chunks(size).scan(past, |at, part| { *at += part.len(); Some((*at - part.len(), *at)) }).collect();
        let (count, end) = (parts.len(), past + tokens.len());
        let window = self.draft.as_ref().map_or(0, Draft::window);
        self.tokens.extend_from_slice(tokens);
        let (all, later) = (&self.tokens, self.later);
        let view = Across(view!(self));
        let turns = Turns { passed: Mutex::new((vec![0; count], false)), moved: Condvar::new() };
        let lanes: Vec<_> = self.lanes.iter_mut().map(Across).collect();
        let side = lanes.len();
        let results: Vec<Result<Option<Across<Buffer>>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = lanes.into_iter().enumerate().map(|(lane, gpu)| {
                let (view, turns, parts) = (&view, &turns, &parts);
                scope.spawn(move || {
                    let (gpu, view) = (gpu, view);
                    let Across(gpu) = gpu;
                    let mut last = None;
                    for chunk in (lane..count).step_by(side) {
                        let (from, to) = parts[chunk];
                        let part = Part {
                            tokens: &all[from..to],
                            recent: &all[from.saturating_sub(gram - 1)..from],
                            past: from,
                            scored: usize::from(chunk + 1 == count),
                            held: false,
                            learns: later + end - to < window,
                        };
                        let turn = Turn { turns, chunk, layer: Cell::new(0) };
                        match view.0.run(gpu, &part, None, Some(&turn)) {
                            Ok([logits, _]) => last = (chunk + 1 == count).then_some(Across(logits)),
                            Err(error) => {
                                turns.stop();
                                return Err(error);
                            }
                        }
                    }
                    Ok(last)
                })
            }).collect();
            workers.into_iter().map(|w| w.join().unwrap_or_else(|_| { turns.stop(); Err(anyhow::anyhow!("a reading thread stopped")) })).collect()
        });
        self.lanes.iter_mut().for_each(Gpu::release);
        let mut logits = None;
        let mut failed = None;
        for result in results {
            match result {
                Ok(found) => logits = found.map(|Across(b)| b).or(logits),
                Err(error) => failed = failed.or(Some(error)),
            }
        }
        if let Some(error) = failed {
            self.reset();
            return Err(error);
        }
        self.neural.reads += 1;
        self.neural.tokens += tokens.len();
        self.neural.seconds += began.elapsed().as_secs_f64();
        logits.context("nothing was read")
    }
}
