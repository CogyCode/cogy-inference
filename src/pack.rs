use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::weights::{Entry, Packing, Weights};

const ROUNDS: usize = 6;
const STARTS: [f32; 4] = [1.0, 0.85, 0.7, 0.55];

struct Unit {
    name: String,
    parts: [Entry; 3],
    packing: Packing,
    inputs: usize,
    rows: usize,
    sets: usize,
    bits: usize,
    source: Option<Source>,
}

struct Source {
    entry: Entry,
    row: usize,
    wide: usize,
}

fn fit_values(values: &[f32], levels: f32) -> (f32, f32) {
    let (first, last) = values.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
    if first == last {
        return (0.0, first);
    }
    let n = values.len() as f32;
    let v1: f32 = values.iter().sum();
    let mut best = (f32::INFINITY, 0.0, 0.0);
    for start in STARTS {
        let spread = (last - first) * start;
        let (mut scale, mut bias) = (spread / levels, (first + last - spread) / 2.0);
        for round in 0..=ROUNDS {
            let inverse = 1.0 / scale;
            let (mut q1, mut q2, mut qv, mut lost) = (0.0, 0.0, 0.0, 0.0);
            for value in values {
                let q = ((value - bias) * inverse + 0.5).clamp(0.0, levels + 0.5) as i32 as f32;
                let gap = value - (q * scale + bias);
                lost += gap * gap;
                q1 += q;
                q2 += q * q;
                qv += q * value;
            }
            if lost < best.0 {
                best = (lost, scale, bias);
            }
            let spread = n * q2 - q1 * q1;
            if round == ROUNDS || spread <= 0.0 {
                break;
            }
            let next = (n * qv - q1 * v1) / spread;
            if next <= 0.0 {
                break;
            }
            (scale, bias) = (next, (v1 - next * q1) / n);
        }
    }
    (best.1, best.2)
}

fn fit(counts: &[f32], levels: f32) -> (f32, f32) {
    let first = counts.iter().position(|n| *n > 0.0).unwrap_or(0) as f32;
    let last = counts.iter().rposition(|n| *n > 0.0).unwrap_or(0) as f32;
    if first == last {
        return (0.0, first);
    }
    let mut best = (f32::INFINITY, 0.0, 0.0);
    for start in STARTS {
        let spread = (last - first) * start;
        let (mut scale, mut bias) = (spread / levels, (first + last - spread) / 2.0);
        for round in 0..=ROUNDS {
            let (mut n, mut q1, mut q2, mut v1, mut qv, mut lost) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (value, count) in counts.iter().enumerate() {
                let value = value as f32;
                let q = ((value - bias) / scale).round().clamp(0.0, levels);
                let gap = value - (q * scale + bias);
                lost += count * gap * gap;
                n += count;
                q1 += count * q;
                q2 += count * q * q;
                v1 += count * value;
                qv += count * q * value;
            }
            if lost < best.0 {
                best = (lost, scale, bias);
            }
            let spread = n * q2 - q1 * q1;
            if round == ROUNDS || spread <= 0.0 {
                break;
            }
            let next = (n * qv - q1 * v1) / spread;
            if next <= 0.0 {
                break;
            }
            (scale, bias) = (next, (v1 - next * q1) / n);
        }
    }
    (best.1, best.2)
}

pub fn pack_rows(bytes: &[u8], group: usize, bits: usize) -> [Vec<u8>; 3] {
    let levels = ((1 << bits) - 1) as f32;
    let (groups, out_bytes) = (bytes.len() / 2 / group, group * bits / 8);
    let mut out = [vec![0u8; groups * out_bytes], Vec::with_capacity(2 * groups), Vec::with_capacity(2 * groups)];
    let mut values = vec![0.0f32; group];
    for (from, target) in bytes.chunks_exact(group * 2).zip(0..groups) {
        for (value, b) in values.iter_mut().zip(from.as_chunks::<2>().0) {
            *value = bf16::from_le_bytes(*b).to_f32();
        }
        let (scale, bias) = fit_values(&values, levels);
        let (scale, bias) = (bf16::from_f32(scale), bf16::from_f32(bias));
        out[1].extend(scale.to_le_bytes());
        out[2].extend(bias.to_le_bytes());
        let (scale, bias) = (scale.to_f32(), bias.to_f32());
        if scale == 0.0 {
            continue;
        }
        let target = &mut out[0][target * out_bytes..(target + 1) * out_bytes];
        for (i, value) in values.iter().enumerate() {
            let bit = i * bits;
            let code = (((value - bias) / scale).round().clamp(0.0, levels) as u16) << (bit % 8);
            target[bit / 8] |= code as u8;
            if code > 255 {
                target[bit / 8 + 1] |= (code >> 8) as u8;
            }
        }
    }
    out
}

impl Unit {
    fn whole(&self, original: &Weights, source: &Source, set: usize) -> [Vec<u8>; 3] {
        let from = (set * source.wide + source.row) * self.inputs * 2;
        let bytes = &original.bytes(&source.entry)[from..from + self.rows * self.inputs * 2];
        pack_rows(bytes, self.packing.group, self.bits)
    }

    fn part(&self, weights: &Weights, set: usize) -> [Vec<u8>; 3] {
        let bits = self.bits;
        let Packing { bits: from, group } = self.packing;
        let part = |i: usize| {
            let all = weights.bytes(&self.parts[i]);
            let each = all.len() / self.sets;
            &all[set * each..(set + 1) * each]
        };
        let (packed, scales, biases) = (part(0), part(1), part(2));
        let groups = self.rows * self.inputs / group;
        let (in_bytes, out_bytes) = (group * from / 8, group * bits / 8);
        let real = |table: &[u8], g: usize| bf16::from_le_bytes([table[2 * g], table[2 * g + 1]]).to_f32();
        let mut out = [vec![0u8; groups * out_bytes], Vec::with_capacity(2 * groups), Vec::with_capacity(2 * groups)];
        let mut codes = vec![0u8; group];
        let levels = ((1 << bits) - 1) as f32;
        for g in 0..groups {
            let bytes = &packed[g * in_bytes..(g + 1) * in_bytes];
            let mut counts = [0.0f32; 256];
            for (i, code) in codes.iter_mut().enumerate() {
                let bit = i * from;
                let high = bytes.get(bit / 8 + 1).map_or(0, |v| *v as u16);
                *code = (((bytes[bit / 8] as u16 | high << 8) >> (bit % 8)) & ((1 << from) - 1)) as u8;
                counts[*code as usize] += 1.0;
            }
            let (scale, bias) = fit(&counts[..1 << from], levels);
            let (old, base) = (real(scales, g), real(biases, g));
            out[1].extend(bf16::from_f32(old * scale).to_le_bytes());
            out[2].extend(bf16::from_f32(base + old * bias).to_le_bytes());
            if scale == 0.0 {
                continue;
            }
            let table: Vec<u16> = (0..1 << from).map(|c| ((c as f32 - bias) / scale).round().clamp(0.0, levels) as u16).collect();
            let target = &mut out[0][g * out_bytes..(g + 1) * out_bytes];
            for (i, code) in codes.iter().enumerate() {
                let bit = i * bits;
                let value = table[*code as usize] << (bit % 8);
                target[bit / 8] |= value as u8;
                if value > 255 {
                    target[bit / 8 + 1] |= (value >> 8) as u8;
                }
            }
        }
        out
    }
}

fn original_name(name: &str) -> String {
    let plain = name.strip_prefix("language_model.").unwrap_or(name);
    plain.strip_prefix("model.").map_or_else(|| plain.to_string(), |rest| format!("model.language_model.{rest}"))
}

fn source(original: &Weights, name: &str, rows: usize, inputs: usize, sets: usize) -> Result<Source> {
    let plain = original_name(name);
    let (found, row, wide, shape) = match plain.split_once(".switch_mlp.") {
        Some((layer, "down_proj")) => (format!("{layer}.experts.down_proj"), 0, rows, vec![sets, rows, inputs]),
        Some((layer, unit)) => (format!("{layer}.experts.gate_up_proj"), if unit == "up_proj" { rows } else { 0 }, 2 * rows, vec![sets, 2 * rows, inputs]),
        None => (format!("{plain}.weight"), 0, rows, vec![sets * rows, inputs]),
    };
    let entry = original.entry(&found)?.clone();
    ensure!(entry.dtype == "BF16" && entry.shape == shape, "the original's {found} is {} {:?}, not BF16 {shape:?}", entry.dtype, entry.shape);
    Ok(Source { entry, row, wide })
}

pub struct Bits {
    pub experts: usize,
    pub others: Option<usize>,
}

fn split(rows: usize) -> usize {
    (1..=64).rev().find(|n| rows.is_multiple_of(*n)).unwrap_or(1)
}

pub fn pack(folder: &Path, original: Option<&Path>, out: &Path, bits: Bits, mut said: impl FnMut(usize, usize)) -> Result<()> {
    ensure!(matches!(bits.experts, 2 | 3 | 4), "experts can be packed at 2, 3 or 4 bits");
    ensure!(bits.others.is_none_or(|b| matches!(b, 2 | 3 | 4 | 5 | 6 | 8)), "the other layers can be packed at 2, 3, 4, 5, 6 or 8 bits");
    ensure!(!out.exists(), "{} is already there", out.display());
    let config = Config::open(folder)?;
    let weights = Weights::open(folder)?;
    let original = original.map(Weights::open).transpose()?;
    let mut names: Vec<&str> = weights.names().filter_map(|n| n.strip_suffix(".scales")).collect();
    names.sort_unstable();
    let mut units = Vec::new();
    for name in names {
        let expert = name.contains(".switch_mlp.");
        if !name.starts_with("language_model.") || name.contains("ngram_embedding") {
            continue;
        }
        let asked = if expert { Some(bits.experts) } else if name.contains("embed_tokens") { None } else { bits.others };
        if asked.is_none() && original.is_none() {
            continue;
        }
        let part = |p: &str| weights.entry(&format!("{name}.{p}")).cloned();
        let parts = [part("weight")?, part("scales")?, part("biases")?];
        let depth = if expert { 3 } else { 2 };
        ensure!(parts[0].shape.len() == depth && parts[1].shape.len() == depth && parts[0].shape[..depth - 1] == parts[1].shape[..depth - 1]
            && parts[2].shape == parts[1].shape && parts[1].dtype == "BF16" && parts[2].dtype == "BF16", "{name} is not packed");
        let inputs = match name.rsplit('.').next().unwrap_or_default() {
            "input_mix_weight_down" | "block_inject_weight" => config.hidden * config.streams,
            "input_mix_weight_up" => config.stream_rank,
            "key_proj" | "value_proj" => config.recall_width,
            "o_proj" => config.heads * config.head_width,
            "out_proj" => config.linear_value_heads * config.linear_value_width,
            "down_proj" if expert => config.expert_width,
            "down_proj" => config.shared_width,
            _ => config.hidden,
        };
        let packing = Packing::of(name, inputs, parts[0].shape[depth - 1], parts[1].shape[depth - 1])?;
        let wanted = asked.unwrap_or(packing.bits);
        if packing.bits > wanted || original.is_some() {
            let rows = parts[0].shape[depth - 2];
            let sets = if expert { config.experts } else { split(rows) };
            let rows = if expert { rows } else { rows / sets };
            let source = original.as_ref().map(|o| source(o, name, rows, inputs, sets)).transpose()?;
            units.push(Unit { name: name.to_string(), parts, packing, inputs, rows, sets, bits: wanted, source });
        }
    }
    ensure!(!units.is_empty(), "the model is already packed that small");
    let mut header = Map::new();
    header.insert("__metadata__".into(), json!({"expert_bits": bits.experts.to_string(), "other_bits": bits.others.map(|b| b.to_string())
        .unwrap_or_else(|| "unchanged".into())}));
    let mut at = 0;
    for unit in &units {
        let groups = unit.inputs / unit.packing.group;
        for (i, (part, last, width)) in [("weight", unit.inputs * unit.bits / 32, 4), ("scales", groups, 2), ("biases", groups, 2)].into_iter().enumerate() {
            let mut shape = unit.parts[i].shape.clone();
            if let Some(end) = shape.last_mut() {
                *end = last;
            }
            let bytes = shape.iter().product::<usize>() * width;
            header.insert(format!("{}.{part}", unit.name), json!({"dtype": unit.parts[i].dtype, "shape": shape, "data_offsets": [at, at + bytes]}));
            at += bytes;
        }
    }
    let mut copies = Vec::new();
    if let Some(original) = &original {
        let mut plain: Vec<&str> = weights.names().map(String::as_str)
            .filter(|n| n.starts_with("language_model.") && !n.contains("ngram_embedding"))
            .filter(|n| weights.entry(n).is_ok_and(|e| e.dtype == "BF16") && !n.ends_with(".scales") && !n.ends_with(".biases"))
            .collect();
        plain.sort_unstable();
        for name in plain {
            let entry = weights.entry(name)?;
            let from = original.entry(&original_name(name))?.clone();
            ensure!(from.dtype == "BF16" && from.bytes == entry.bytes, "the original's {name} has a different size");
            header.insert(name.into(), json!({"dtype": "BF16", "shape": entry.shape, "data_offsets": [at, at + entry.bytes]}));
            at += entry.bytes;
            copies.push(from);
        }
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize((text.len() + 8).next_multiple_of(16384) - 8, b' ');
    let partial = out.with_extension("partial");
    let mut file = BufWriter::new(File::create(&partial).with_context(|| format!("{} cannot be written", partial.display()))?);
    file.write_all(&(text.len() as u64).to_le_bytes())?;
    file.write_all(&text)?;
    let threads = std::thread::available_parallelism()?.get();
    for (done, unit) in units.iter().enumerate() {
        said(done, units.len());
        let next = AtomicUsize::new(0);
        let mut made: Vec<(usize, [Vec<u8>; 3])> = std::thread::scope(|scope| {
            let work = || {
                let mut mine = Vec::new();
                loop {
                    let set = next.fetch_add(1, Ordering::Relaxed);
                    if set >= unit.sets {
                        return mine;
                    }
                    mine.push((set, match (&original, &unit.source) {
                        (Some(original), Some(source)) => unit.whole(original, source, set),
                        _ => unit.part(&weights, set),
                    }));
                }
            };
            let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
            workers.into_iter().flat_map(|w| w.join().expect("a packer never panics")).collect()
        });
        made.sort_unstable_by_key(|(set, _)| *set);
        for part in 0..3 {
            for (_, parts) in &made {
                file.write_all(&parts[part])?;
            }
        }
    }
    if let Some(original) = &original {
        for entry in &copies {
            file.write_all(original.bytes(entry))?;
        }
    }
    file.into_inner().context("the file cannot be finished")?.sync_all()?;
    std::fs::rename(&partial, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_even_values_fit_exactly() {
        let mut counts = [0.0; 16];
        [1, 5, 9, 13].iter().for_each(|i| counts[*i] = 3.0);
        let (scale, bias) = fit(&counts, 3.0);
        assert!((scale - 4.0).abs() < 1e-4 && (bias - 1.0).abs() < 1e-4, "{scale} {bias}");
    }

    #[test]
    fn a_flat_group_keeps_its_value() {
        let mut counts = [0.0; 16];
        counts[6] = 64.0;
        assert_eq!(fit(&counts, 3.0), (0.0, 6.0));
    }

    #[test]
    fn one_outlier_does_not_take_the_range() {
        let mut counts = [0.0; 16];
        (5..9).for_each(|i| counts[i] = 15.0);
        counts[15] = 1.0;
        let lost = |(scale, bias): (f32, f32)| counts.iter().enumerate().map(|(v, n)| {
            let q = ((v as f32 - bias) / scale).round().clamp(0.0, 3.0);
            n * (v as f32 - q * scale - bias).powi(2)
        }).sum::<f32>();
        assert!(lost(fit(&counts, 3.0)) < lost((10.0 / 3.0, 5.0)));
    }
}
