use std::path::Path;

use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::Value;

use crate::config::Config;
use crate::draft::dense;
use crate::gpu::{Buffer, Call, Gpu, Pass, Shape};
use crate::weights::Weights;

const FLOAT: usize = 4;
const LANES: usize = 32;
const EPS: f32 = 1e-6;
const FORMAT: &str = "mlx_serve_looped_qwen4_exp_v1";

struct Low {
    down: Buffer,
    up: Buffer,
    sizes: [usize; 3],
}

struct Entry {
    gate: Buffer,
    gain: Buffer,
}

struct Blend {
    layer: usize,
    norm: Buffer,
    low: Low,
    passes: Vec<[Buffer; 2]>,
}

pub struct Loops {
    pub passes: usize,
    pub first: usize,
    pub end: usize,
    norms: [Buffer; 2],
    low: Low,
    entries: Vec<Entry>,
    blends: Vec<Blend>,
}

struct Reader<'a> {
    gpu: &'a Gpu,
    weights: &'a Weights,
    shape: [usize; 2],
    used: Vec<String>,
}

impl Reader<'_> {
    fn streams(&mut self, name: &str) -> Result<Buffer> {
        let entry = self.weights.entry(name)?;
        ensure!(entry.shape == self.shape, "{name} is {:?}, not {:?}", entry.shape, self.shape);
        let values = self.weights.floats(name)?;
        ensure!(values.iter().all(|v| v.is_finite()), "{name} holds a number that is not finite");
        let buffer = self.gpu.buffer(values.len() * FLOAT)?;
        buffer.write(&values);
        self.used.push(name.to_string());
        Ok(buffer)
    }

    fn turned(&mut self, name: &str, inputs: usize, outputs: Option<usize>) -> Result<(Buffer, usize)> {
        let shape = self.weights.entry(name)?.shape.clone();
        ensure!(shape.len() == 2 && shape[0] == inputs && outputs.is_none_or(|o| o == shape[1]), "{name} is {shape:?}, which does not fit {inputs} inputs");
        let values = self.weights.floats(name)?;
        ensure!(values.iter().all(|v| v.is_finite()), "{name} holds a number that is not finite");
        let outputs = shape[1];
        let turned: Vec<bf16> = (0..outputs).flat_map(|o| values.iter().skip(o).step_by(outputs)).map(|v| bf16::from_f32(*v)).collect();
        let buffer = self.gpu.buffer(turned.len() * 2)?;
        buffer.write(&turned);
        self.used.push(name.to_string());
        Ok((buffer, outputs))
    }

    fn low(&mut self, down: &str, up: &str, inputs: usize, outputs: usize) -> Result<Low> {
        let (down, rank) = self.turned(down, inputs, None)?;
        let (up, _) = self.turned(up, rank, Some(outputs))?;
        Ok(Low { down, up, sizes: [inputs, rank, outputs] })
    }
}

impl Low {
    fn apply(&self, pass: &mut Pass, x: &Buffer, y: &Buffer, rows: usize) -> Result<()> {
        let [inputs, rank, outputs] = self.sizes;
        let low = pass.gpu.scratch("loop_low", rows * rank * FLOAT)?;
        dense(pass, &self.down, [inputs, rank], x, &low, rows)?;
        dense(pass, &self.up, [rank, outputs], &low, y, rows)
    }
}

impl Loops {
    pub fn open(folder: &Path, gpu: &Gpu, config: &Config) -> Result<Self> {
        let path = folder.join("loop_adapter_mlx.json");
        let said: Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("{} cannot be read", path.display()))?)?;
        let count = |name: &str| said[name].as_u64().map(|n| n as usize).with_context(|| format!("{} has no {name}", path.display()));
        ensure!(said["format"] == FORMAT, "{} is {}, not {FORMAT}", path.display(), said["format"]);
        for (name, wanted) in [("mixer_source", Value::from("core_exit")), ("s_hat_mode", Value::from("rms_match")), ("delta_rms_match", Value::from(true)),
            ("sushi_compat", Value::from(false)), ("loop_cd_omega", Value::from(0.0)), ("has_dflash_bridges", Value::from(false))] {
            ensure!(said[name] == wanted, "this engine runs loops with {name} {wanted}, and {} says {}", path.display(), said[name]);
        }
        let (passes, first, end) = (count("num_passes")?, count("core_start")?, count("core_end")?);
        ensure!(passes >= 2, "{} runs the layers once", path.display());
        ensure!(first < end && end <= config.linear_layers.len(), "the loop covers layers the model does not have");
        ensure!(count("hidden_size")? == config.hidden && count("hc_count")? == config.streams, "the loop is for a different model");
        ensure!(config.recall_layers.iter().all(|layer| !(first..end).contains(layer)), "the loop covers an n-gram layer");
        let mixed = said["mixer_layers"].as_array().context("the loop names no mixer layers")?.iter()
            .map(|v| v.as_u64().map(|n| n as usize).filter(|n| (first..end).contains(n)).context("a mixer layer is outside the loop"))
            .collect::<Result<Vec<_>>>()?;
        let weights = Weights::open_file(&folder.join("loop_adapter_mlx.safetensors")).with_context(|| format!("{} has no usable loop_adapter_mlx.safetensors", folder.display()))?;
        let wide = config.hidden * config.streams;
        let mut read = Reader { gpu, weights: &weights, shape: [config.streams, config.hidden], used: Vec::new() };
        let norms = [read.streams("workspace_entry.norm_s.weight")?, read.streams("workspace_entry.norm_a.weight")?];
        let low = read.low("workspace_entry.entry_a_t", "workspace_entry.entry_b_t", 2 * wide, wide)?;
        let entries = (1..passes)
            .map(|p| Ok(Entry { gate: read.streams(&format!("pass.{p}.workspace_entry.gs_tanh"))?, gain: read.streams(&format!("pass.{p}.workspace_entry.gm_tanh"))? }))
            .collect::<Result<Vec<_>>>()?;
        let blends = mixed.into_iter()
            .map(|layer| Ok(Blend {
                layer,
                norm: read.streams(&format!("mixer.{layer}.norm.weight"))?,
                low: read.low(&format!("mixer.{layer}.mix_a_t"), &format!("mixer.{layer}.mix_b_t"), wide, wide)?,
                passes: (1..passes)
                    .map(|p| Ok([read.streams(&format!("pass.{p}.mixer.{layer}.one_plus_dkappa_tanh"))?, read.streams(&format!("pass.{p}.mixer.{layer}.gamma_tanh"))?]))
                    .collect::<Result<Vec<_>>>()?,
            }))
            .collect::<Result<Vec<_>>>()?;
        let used = read.used;
        if let Some(name) = weights.names().find(|name| !used.contains(name) && !used.contains(&format!("{name}_tanh"))) {
            anyhow::bail!("the loop holds {name}, which this engine does not run");
        }
        Ok(Self { passes, first, end, norms, low, entries, blends })
    }

    fn norm(&self, pass: &mut Pass, c: &Config, [x, weight, y]: [&Buffer; 3], stride: usize, rows: usize) -> Result<()> {
        pass.groups(Call { kernel: "loop_norm", shape: Shape::default(), buffers: &[x, weight, y],
            parameters: &[c.hidden as u32, c.streams as u32, EPS.to_bits(), stride as u32], local: &[] }, [c.streams, rows, 1], LANES)
    }

    pub fn leave(&self, pass: &mut Pass, c: &Config, state: &Buffer, rows: usize) -> Result<()> {
        let wide = c.hidden * c.streams;
        let anchor = pass.gpu.scratch("loop_anchor", rows * wide * FLOAT)?;
        copy(pass, state, &anchor, rows * wide)
    }

    pub fn enter(&self, pass: &mut Pass, c: &Config, state: &Buffer, turn: usize, rows: usize) -> Result<()> {
        let wide = c.hidden * c.streams;
        let anchor = pass.gpu.scratch("loop_anchor", rows * wide * FLOAT)?;
        let before = pass.gpu.scratch("loop_before", rows * wide * FLOAT)?;
        let joined = pass.gpu.scratch("loop_joined", rows * 2 * wide * FLOAT)?;
        let change = pass.gpu.scratch("loop_change", rows * wide * FLOAT)?;
        copy(pass, state, &before, rows * wide)?;
        self.norm(pass, c, [&before, &self.norms[0], &joined], 2 * wide, rows)?;
        self.norm(pass, c, [&anchor, &self.norms[1], &joined.at(wide * FLOAT)], 2 * wide, rows)?;
        self.low.apply(pass, &joined, &change, rows)?;
        let entry = &self.entries[turn - 1];
        pass.groups(Call { kernel: "loop_enter", shape: Shape::default(), buffers: &[&anchor, &joined, &change, &entry.gate, &entry.gain, state],
            parameters: &[c.hidden as u32, c.streams as u32, EPS.to_bits()], local: &[] }, [c.streams, rows, 1], LANES)
    }

    pub fn blends(&self, layer: usize) -> bool {
        self.blends.iter().any(|b| b.layer == layer)
    }

    pub fn blend(&self, pass: &mut Pass, c: &Config, state: &Buffer, layer: usize, turn: usize, rows: usize) -> Result<()> {
        let blend = self.blends.iter().find(|b| b.layer == layer).context("this layer does not blend")?;
        let wide = c.hidden * c.streams;
        let before = pass.gpu.scratch("loop_before", rows * wide * FLOAT)?;
        let normed = pass.gpu.scratch("loop_joined", rows * 2 * wide * FLOAT)?;
        let change = pass.gpu.scratch("loop_change", rows * wide * FLOAT)?;
        self.norm(pass, c, [&before, &blend.norm, &normed], wide, rows)?;
        blend.low.apply(pass, &normed, &change, rows)?;
        let [keep, gain] = &blend.passes[turn - 1];
        pass.groups(Call { kernel: "loop_blend", shape: Shape::default(), buffers: &[state, &change, keep, gain],
            parameters: &[c.hidden as u32, c.streams as u32, EPS.to_bits()], local: &[] }, [c.streams, rows, 1], LANES)
    }
}

fn copy(pass: &mut Pass, from: &Buffer, to: &Buffer, count: usize) -> Result<()> {
    pass.threads(Call { kernel: "copy_floats", shape: Shape::default(), buffers: &[from, to], parameters: &[], local: &[] }, [count, 1, 1])
}
