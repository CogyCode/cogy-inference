use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use memmap2::{Advice, Mmap};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Entry {
    pub file: usize,
    pub offset: usize,
    pub bytes: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
}

pub struct Weights {
    files: Vec<Mmap>,
    handles: Vec<File>,
    entries: HashMap<String, Entry>,
}

impl Weights {
    pub fn open(folder: &Path) -> Result<Self> {
        let mut paths: Vec<_> = std::fs::read_dir(folder)
            .with_context(|| format!("{} cannot be read", folder.display()))?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        paths.retain(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("model") && n.ends_with(".safetensors"))
        });
        paths.sort();
        ensure!(!paths.is_empty(), "{} holds no model*.safetensors", folder.display());
        let mut weights = Self { files: Vec::new(), handles: Vec::new(), entries: HashMap::new() };
        for path in &paths {
            weights.add(path).with_context(|| format!("{} cannot be used", path.display()))?;
        }
        Ok(weights)
    }

    pub fn open_file(path: &Path) -> Result<Self> {
        let mut weights = Self { files: Vec::new(), handles: Vec::new(), entries: HashMap::new() };
        weights.add(path)?;
        Ok(weights)
    }

    pub fn replace(&mut self, path: &Path) -> Result<()> {
        let other = Self::open_file(path).with_context(|| format!("{} cannot be used", path.display()))?;
        for (name, mut entry) in other.entries {
            entry.file += self.files.len();
            ensure!(self.entries.insert(name.clone(), entry).is_some(), "{} holds {name}, which the model does not have", path.display());
        }
        self.files.extend(other.files);
        self.handles.extend(other.handles);
        Ok(())
    }

    fn add(&mut self, path: &Path) -> Result<()> {
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        ensure!(map.len() >= 8, "file is shorter than its header");
        let header = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let start = header.checked_add(8).filter(|end| *end <= map.len()).context("header runs past the file")?;
        let listed: HashMap<String, Value> = serde_json::from_slice(&map[8..start])?;
        for (name, entry) in listed {
            if name == "__metadata__" {
                continue;
            }
            let offsets = entry["data_offsets"].as_array().filter(|offsets| offsets.len() == 2).context("tensor has no data_offsets")?;
            let (from, to) = (number(&offsets[0])?, number(&offsets[1])?);
            ensure!(from <= to && to <= map.len() - start, "{name} runs past the file");
            let shape = entry["shape"].as_array().context("tensor has no shape")?.iter().map(number).collect::<Result<Vec<_>>>()?;
            let dtype = entry["dtype"].as_str().context("tensor has no dtype")?.to_string();
            let width: usize = match dtype.as_str() {
                "BF16" | "F16" => 2,
                "U32" | "F32" => 4,
                "I64" => 8,
                _ => 0,
            };
            let size = shape.iter().try_fold(width, |size, side| size.checked_mul(*side)).with_context(|| format!("{name}'s shape is too large"))?;
            ensure!(width == 0 || size == to - from, "{name}'s size does not match its shape");
            let entry = Entry { file: self.files.len(), offset: start + from, bytes: to - from, dtype, shape };
            ensure!(self.entries.insert(name.clone(), entry).is_none(), "{name} is listed twice");
        }
        self.files.push(map);
        self.handles.push(file);
        Ok(())
    }

    pub fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).with_context(|| format!("the model has no tensor {name}"))
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn file(&self, index: usize) -> &File {
        &self.handles[index]
    }

    pub fn bytes(&self, entry: &Entry) -> &[u8] {
        &self.files[entry.file][entry.offset..entry.offset + entry.bytes]
    }

    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let entry = self.entry(name)?;
        ensure!(entry.dtype == "BF16" && entry.shape.len() == 2 && row < entry.shape[0], "{name} has no BF16 row {row}");
        let each = entry.bytes / entry.shape[0];
        let bytes = &self.bytes(entry)[row * each..(row + 1) * each];
        Ok(bytes.as_chunks::<2>().0.iter().map(|b| bf16::from_le_bytes(*b).to_f32()).collect())
    }

    pub fn integers(&self, name: &str) -> Result<Vec<i64>> {
        let entry = self.entry(name)?;
        ensure!(entry.dtype == "I64", "{name} is {}, not I64", entry.dtype);
        Ok(self.bytes(entry).as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect())
    }

    pub fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let bytes = self.bytes(entry);
        match entry.dtype.as_str() {
            "F32" => Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
            "BF16" => Ok(bytes.as_chunks::<2>().0.iter().map(|b| bf16::from_le_bytes(*b).to_f32()).collect()),
            other => bail!("{name} is {other}, not floating point"),
        }
    }
}

fn number(value: &Value) -> Result<usize> {
    value.as_u64().map(|n| n as usize).context("expected a whole number")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing {
    pub bits: usize,
    pub group: usize,
}

impl Packing {
    pub fn of(name: &str, inputs: usize, words: usize, groups: usize) -> Result<Self> {
        ensure!(groups > 0 && inputs.is_multiple_of(32) && inputs.is_multiple_of(groups) && (words * 32).is_multiple_of(inputs),
            "{name} is not packed for {inputs} inputs");
        let packing = Self { bits: words * 32 / inputs, group: inputs / groups };
        ensure!(matches!(packing.bits, 2 | 3 | 4 | 5 | 6 | 8), "{name} is packed at {} bits", packing.bits);
        ensure!(packing.group.is_multiple_of(32), "{name} has groups of {}", packing.group);
        Ok(packing)
    }
}

pub struct Rows {
    weight: Entry,
    scales: Entry,
    biases: Entry,
    packing: Packing,
    pub count: usize,
    pub width: usize,
}

impl Rows {
    pub fn open(weights: &Weights, prefix: &str, width: usize) -> Result<Self> {
        let weight = weights.entry(&format!("{prefix}.weight"))?.clone();
        let scales = weights.entry(&format!("{prefix}.scales"))?.clone();
        let biases = weights.entry(&format!("{prefix}.biases"))?.clone();
        ensure!(weight.dtype == "U32" && weight.shape.len() == 2, "{prefix} is not a packed table");
        ensure!(scales.dtype == "BF16" && biases.dtype == "BF16" && scales.shape == biases.shape
            && scales.shape.len() == 2 && scales.shape[0] == weight.shape[0], "{prefix} has unusable scales");
        let packing = Packing::of(prefix, width, weight.shape[1], scales.shape[1])?;
        Ok(Self { count: weight.shape[0], weight, scales, biases, packing, width })
    }

    pub fn expect(&self, weights: &Weights, row: usize) {
        for entry in [&self.weight, &self.scales, &self.biases] {
            let each = entry.bytes / self.count;
            drop(weights.files[entry.file].advise_range(Advice::WillNeed, entry.offset + row * each, each));
        }
    }

    pub fn read(&self, weights: &Weights, row: usize, scale: f32, out: &mut [f32]) {
        let Packing { bits, group } = self.packing;
        let stride = self.width * bits / 8;
        let words = &weights.bytes(&self.weight)[row * stride..(row + 1) * stride];
        let groups = self.width / group;
        let table = |entry: &Entry, g: usize| {
            let at = (row * groups + g) * 2;
            let bytes = weights.bytes(entry);
            bf16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
        };
        for (g, values) in out.chunks_exact_mut(group).enumerate() {
            let (s, b) = (table(&self.scales, g), table(&self.biases, g));
            for (i, out) in values.iter_mut().enumerate() {
                let bit = (g * group + i) * bits;
                let low = words[bit / 8] as u32;
                let high = words.get(bit / 8 + 1).map_or(0, |v| *v as u32);
                let value = ((low | high << 8) >> (bit % 8)) & ((1 << bits) - 1);
                *out = (value as f32 * s + b) * scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(name: &str, header: &str) -> Result<Weights> {
        let path = std::env::temp_dir().join(format!("cogy-weights-{name}-{}", std::process::id()));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend([0; 8]);
        std::fs::write(&path, bytes).unwrap();
        let opened = Weights::open_file(&path);
        std::fs::remove_file(path).unwrap();
        opened
    }

    #[test]
    fn a_tensor_that_lies_about_its_size_is_refused() {
        assert!(open("good", r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#).is_ok());
        for (i, entry) in [
            r#""shape": [2], "data_offsets": [0, 18446744073709551615]"#,
            r#""shape": [2], "data_offsets": [0, 9]"#,
            r#""shape": [4611686018427387906], "data_offsets": [0, 8]"#,
            r#""shape": [4294967296, 4294967296, 2], "data_offsets": [0, 8]"#,
            r#""shape": [2], "data_offsets": [0]"#,
            r#""shape": [2], "data_offsets": []"#,
        ].into_iter().enumerate() {
            assert!(open(&i.to_string(), &format!(r#"{{"a": {{"dtype": "F32", {entry}}}}}"#)).is_err(), "{entry}");
        }
    }
}
