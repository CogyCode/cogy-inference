use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::pack::{Bits, pack_rows};
use crate::weights::{Entry, Weights};

const TABLE_BITS: usize = 4;
const EMBEDDING_BITS: usize = 8;
const HEAD_BITS: usize = 6;
const CARRIED: [&str; 9] = ["generation_config.json", "preprocessor_config.json", "LICENSE", "tokenizer_config.json", "tiktoken.model",
    "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json", "tokenizer-compat/merges.txt"];

struct Packed {
    name: String,
    from: Entry,
    shape: Vec<usize>,
    sets: usize,
    step: usize,
    start: usize,
    length: usize,
    bits: usize,
    group: usize,
}

struct Copied {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn new_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        return Some(format!("language_model.model.{}", rest.replace(".ngram_embedding.shard_", ".ngram_embedding.shards.")));
    }
    if let Some(rest) = name.strip_prefix("model.visual.") {
        return Some(format!("vision_tower.{rest}"));
    }
    name.starts_with("lm_head.").then(|| format!("language_model.{name}"))
}

fn packed(name: String, from: &Entry, bits: usize, half: Option<usize>) -> Result<Packed> {
    let shape = from.shape.clone();
    let inputs = *shape.last().context("a matrix has no shape")?;
    let group = if inputs.is_multiple_of(64) && !name.contains("ngram_embedding") { 64 } else { 32 };
    ensure!(inputs.is_multiple_of(group), "{name} has {inputs} inputs, which cannot be packed");
    let (mut sets, mut rows) = if shape.len() == 3 { (shape[0], shape[1]) } else { (1, shape[0]) };
    let step = rows * inputs * 2;
    if half.is_some() {
        ensure!(rows.is_multiple_of(2), "{name} is not two joined matrices");
        rows /= 2;
    }
    let (mut step, length) = (step, rows * inputs * 2);
    let mut each = length;
    if shape.len() == 2 {
        let parts = (1..=256).rev().find(|n| rows.is_multiple_of(*n)).unwrap_or(1);
        (sets, each) = (parts, length / parts);
        step = each;
    }
    let shape = if from.shape.len() == 3 { vec![from.shape[0], rows, inputs] } else { vec![rows, inputs] };
    Ok(Packed { name, from: from.clone(), shape, sets, step, start: half.unwrap_or(0) * length, length: each, bits, group })
}

fn copied(weights: &Weights, name: String, from: &Entry) -> Result<Copied> {
    let (mut shape, mut bytes) = (from.shape.clone(), weights.bytes(from).to_vec());
    if name.ends_with("conv1d.weight") {
        ensure!(shape.len() == 3 && shape[1] == 1, "{name} has an unexpected shape");
        shape.swap(1, 2);
    }
    if name.ends_with("patch_embed.proj.weight") {
        ensure!(shape.len() == 5, "{name} has an unexpected shape");
        let [out, colours, frames, high, wide] = [shape[0], shape[1], shape[2], shape[3], shape[4]];
        let old = std::mem::take(&mut bytes);
        for o in 0..out {
            for place in 0..frames * high * wide {
                for c in 0..colours {
                    let at = ((o * colours + c) * frames * high * wide + place) * 2;
                    bytes.extend_from_slice(&old[at..at + 2]);
                }
            }
        }
        shape = vec![out, frames, high, wide, colours];
    }
    Ok(Copied { name, dtype: from.dtype.clone(), shape, bytes })
}

pub fn convert(original: &Path, out: &Path, bits: Bits, mut said: impl FnMut(usize, usize)) -> Result<()> {
    ensure!(matches!(bits.experts, 2 | 3 | 4 | 5 | 6 | 8), "experts can be packed at 2, 3, 4, 5, 6 or 8 bits");
    let others = bits.others.context("say how many bits the other layers take")?;
    ensure!(matches!(others, 2 | 3 | 4 | 5 | 6 | 8), "the other layers can be packed at 2, 3, 4, 5, 6 or 8 bits");
    ensure!(!out.exists(), "{} is already there", out.display());
    Config::open(original)?;
    let weights = Weights::open(original)?;
    let mut names: Vec<&str> = weights.names().map(String::as_str).collect();
    names.sort_unstable();
    let (mut experts, mut layers, mut table, mut copies) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for old in names {
        let Some(name) = new_name(old) else { continue };
        let entry = weights.entry(old)?;
        ensure!(matches!(entry.dtype.as_str(), "BF16" | "I64"), "{old} is {}: this is not the full-precision model", entry.dtype);
        if let Some(layer) = name.strip_suffix(".experts.gate_up_proj") {
            for (half, unit) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                experts.push(packed(format!("{layer}.switch_mlp.{unit}"), entry, bits.experts, Some(half))?);
            }
        } else if let Some(layer) = name.strip_suffix(".experts.down_proj") {
            experts.push(packed(format!("{layer}.switch_mlp.down_proj"), entry, bits.experts, None)?);
        } else if let Some(matrix) = name.strip_suffix(".weight").filter(|n| {
            n.starts_with("language_model.") && entry.shape.len() == 2 && !n.ends_with(".mlp.gate")
        }) {
            let words = matrix.contains("ngram_embedding");
            let bits = match matrix {
                _ if words => TABLE_BITS,
                "language_model.lm_head" => others.min(HEAD_BITS),
                "language_model.model.embed_tokens" => EMBEDDING_BITS,
                _ => others,
            };
            (if words { &mut table } else { &mut layers }).push(packed(matrix.into(), entry, bits, None)?);
        } else {
            if let Some(words) = name.strip_suffix(".layer_multipliers") {
                copies.push(Copied { name: format!("{words}.ngram_embedding.weight_scale"), dtype: "BF16".into(), shape: vec![1],
                    bytes: bf16::ONE.to_le_bytes().into() });
            }
            copies.push(copied(&weights, name, entry)?);
        }
    }
    ensure!(!experts.is_empty() && !layers.is_empty(), "{} is not a Qwen4 mixture-of-experts model", original.display());
    let partial = out.with_extension("partial");
    ensure!(!partial.exists(), "{} is left from a conversion that did not finish: remove it first", partial.display());
    std::fs::create_dir_all(partial.join("tokenizer-compat"))?;
    for name in CARRIED {
        std::fs::copy(original.join(name), partial.join(name)).with_context(|| format!("{} cannot be copied", original.join(name).display()))?;
    }
    let template = original.join("tokenizer-compat/chat_template.jinja");
    std::fs::copy(&template, partial.join("chat_template.jinja")).with_context(|| format!("{} cannot be copied", template.display()))?;
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(original.join("config.json"))?)?;
    config["cogy_inference"] = json!({"expert_bits": bits.experts, "other_bits": others});
    std::fs::write(partial.join("config.json"), serde_json::to_string_pretty(&config)?)?;
    let all = experts.len() + layers.len() + table.len();
    let mut done = 0;
    for (file, units, copies) in [("model-layers.safetensors", layers, copies), ("model-experts.safetensors", experts, Vec::new()),
        ("model-words.safetensors", table, Vec::new())] {
        write(&partial.join(file), &weights, &units, &copies, || {
            said(done, all);
            done += 1;
        })?;
    }
    std::fs::rename(&partial, out)?;
    Ok(())
}

fn write(path: &Path, weights: &Weights, units: &[Packed], copies: &[Copied], mut said: impl FnMut()) -> Result<()> {
    let mut header = Map::new();
    let mut at = 0;
    let mut list = |name: String, dtype: &str, shape: &[usize], bytes: usize| {
        header.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}));
        at += bytes;
    };
    for unit in units {
        let values: usize = unit.shape.iter().product();
        let inputs = unit.shape[unit.shape.len() - 1];
        let shaped = |last: usize| [&unit.shape[..unit.shape.len() - 1], &[last]].concat();
        list(format!("{}.weight", unit.name), "U32", &shaped(inputs * unit.bits / 32), values * unit.bits / 8);
        list(format!("{}.scales", unit.name), "BF16", &shaped(inputs / unit.group), values / unit.group * 2);
        list(format!("{}.biases", unit.name), "BF16", &shaped(inputs / unit.group), values / unit.group * 2);
    }
    for copy in copies {
        list(copy.name.clone(), &copy.dtype, &copy.shape, copy.bytes.len());
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize((text.len() + 8).next_multiple_of(16384) - 8, b' ');
    let mut file = BufWriter::new(File::create(path).with_context(|| format!("{} cannot be written", path.display()))?);
    file.write_all(&(text.len() as u64).to_le_bytes())?;
    file.write_all(&text)?;
    let threads = std::thread::available_parallelism()?.get();
    for unit in units {
        said();
        let bytes = weights.bytes(&unit.from);
        let next = AtomicUsize::new(0);
        let work = || {
            let mut mine = Vec::new();
            loop {
                let set = next.fetch_add(1, Ordering::Relaxed);
                if set >= unit.sets {
                    return mine;
                }
                let from = set * unit.step + unit.start;
                mine.push((set, pack_rows(&bytes[from..from + unit.length], unit.group, unit.bits)));
            }
        };
        let mut made: Vec<(usize, [Vec<u8>; 3])> = std::thread::scope(|scope| {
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
    for copy in copies {
        file.write_all(&copy.bytes)?;
    }
    file.into_inner().context("the file cannot be finished")?.sync_all()?;
    Ok(())
}
