use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub vocabulary: usize,
    pub linear_layers: Vec<bool>,
    pub eps: f32,
    pub streams: usize,
    pub stream_rank: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_width: usize,
    pub rotated: usize,
    pub rope_base: f32,
    pub linear_key_heads: usize,
    pub linear_value_heads: usize,
    pub linear_key_width: usize,
    pub linear_value_width: usize,
    pub linear_taps: usize,
    pub experts: usize,
    pub picks: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub index_heads: usize,
    pub index_width: usize,
    pub index_ratio: usize,
    pub index_blocks: usize,
    pub recall_layers: Vec<usize>,
    pub recall_width: usize,
    pub recall_taps: usize,
    pub gram: usize,
    pub gram_heads: usize,
    pub gram_shards: usize,
    pub separator: u32,
    pub stops: Vec<u32>,
    pub longest: usize,
    pub axes: Vec<u32>,
    pub vision: Option<Vision>,
}

#[derive(Clone, Debug)]
pub struct Vision {
    pub layers: usize,
    pub hidden: usize,
    pub inner: usize,
    pub out: usize,
    pub heads: usize,
    pub patch: usize,
    pub frames: usize,
    pub merge: usize,
    pub places: usize,
    pub least: usize,
    pub most: usize,
    pub token: u32,
}

struct Fields<'a>(&'a Value);

impl Fields<'_> {
    fn count(&self, name: &str) -> Result<usize> {
        self.0[name].as_u64().map(|n| n as usize).with_context(|| format!("config.json has no whole number {name}"))
    }

    fn real(&self, name: &str) -> Result<f64> {
        self.0[name].as_f64().with_context(|| format!("config.json has no number {name}"))
    }

    fn require(&self, name: &str, wanted: Value) -> Result<()> {
        ensure!(self.0[name] == wanted, "config.json has {name} {}, and only {wanted} is supported", self.0[name]);
        Ok(())
    }
}

impl Config {
    pub fn open(folder: &Path) -> Result<Self> {
        let path = folder.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("{} cannot be read", path.display()))?;
        let mut whole: Value = serde_json::from_str(&text)?;
        if whole["eos_token_id"].is_null() {
            let path = folder.join("generation_config.json");
            let said: Value = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("{} cannot be read", path.display()))?)?;
            whole["eos_token_id"] = said["eos_token_id"].clone();
        }
        Self::parse(&whole)
    }

    pub fn parse(whole: &Value) -> Result<Self> {
        let kind = &whole["model_type"];
        ensure!(kind == "qwen4_exp" || kind == "qwen4_moe", "config.json has model_type {kind}, and only qwen4_moe and qwen4_exp are supported");
        let text = Fields(&whole["text_config"]);
        text.require("output_gate_type", "sigmoid".into())?;
        text.require("hidden_act", "silu".into())?;
        text.require("attention_bias", false.into())?;
        text.require("tie_word_embeddings", false.into())?;
        text.require("indexer_kv_heads", 1.into())?;
        let rope = Fields(&text.0["rope_parameters"]);
        let kind = rope.0.get("type").or(rope.0.get("rope_type"));
        ensure!(kind.and_then(Value::as_str) == Some("default"), "only default rope is supported");
        let linear_layers = text.0["layer_types"].as_array().context("config.json has no layer_types")?
            .iter()
            .map(|kind| match kind.as_str() {
                Some("linear_attention") => Ok(true),
                Some("full_attention" | "qwen_sparse_attention") => Ok(false),
                _ => bail!("layer type {kind} is not supported"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(linear_layers.len() == text.count("num_hidden_layers")?, "layer_types does not list every layer");
        let recall_layers = text.0["ple_layer_ids"].as_array().context("config.json has no ple_layer_ids")?
            .iter()
            .map(|id| {
                let id = id.as_u64().filter(|id| *id >= 1 && *id as usize <= linear_layers.len()).context("bad ple_layer_ids")?;
                Ok(id as usize - 1)
            })
            .collect::<Result<Vec<_>>>()?;
        let stops = match &whole["eos_token_id"] {
            Value::Array(ids) => ids.iter().map(token).collect::<Result<Vec<_>>>()?,
            id => vec![token(id)?],
        };
        let head_width = text.count("head_dim")?;
        let ratio = text.count("indexer_compress_ratio")?;
        ensure!(ratio > 0, "indexer_compress_ratio is 0");
        let mut config = Self {
            hidden: text.count("hidden_size")?,
            vocabulary: text.count("vocab_size")?,
            linear_layers,
            eps: text.real("rms_norm_eps")? as f32,
            streams: text.count("hc_count")?,
            stream_rank: text.count("hc_lowrank")?,
            heads: text.count("num_attention_heads")?,
            key_heads: text.count("num_key_value_heads")?,
            head_width,
            rotated: (head_width as f64 * rope.real("partial_rotary_factor")?) as usize,
            rope_base: rope.real("rope_theta")? as f32,
            linear_key_heads: text.count("linear_num_key_heads")?,
            linear_value_heads: text.count("linear_num_value_heads")?,
            linear_key_width: text.count("linear_key_head_dim")?,
            linear_value_width: text.count("linear_value_head_dim")?,
            linear_taps: text.count("linear_conv_kernel_dim")?,
            experts: text.count("num_experts")?,
            picks: text.count("num_experts_per_tok")?,
            expert_width: text.count("moe_intermediate_size")?,
            shared_width: text.count("shared_expert_intermediate_size")?,
            index_heads: text.count("indexer_n_heads")?,
            index_width: text.count("indexer_head_dim")?,
            index_ratio: ratio,
            index_blocks: text.count("indexer_budget")? / ratio,
            recall_layers,
            recall_width: text.count("ple_embed_dim")?,
            recall_taps: text.count("ple_conv_kernel_size")?,
            gram: text.count("ngram_size")?,
            gram_heads: text.count("heads_per_ngram")?,
            gram_shards: text.count("split_ngram_parts")?,
            separator: token(&text.0["eos_token_id"])?,
            stops,
            longest: text.count("max_position_embeddings")?,
            axes: Vec::new(),
            vision: if whole["vision_config"].is_null() { None } else { Some(vision(whole)?) },
        };
        let share = |i: usize| rope.0["mrope_section"][i].as_u64().map(|n| n as usize).context("config.json has no mrope_section");
        let (rows, columns) = (share(1)?, share(2)?);
        config.axes = (0..config.rotated / 2)
            .map(|i| match i % 3 {
                1 if i < rows * 3 => 1,
                2 if i < columns * 3 => 2,
                _ => 0,
            })
            .collect();
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        ensure!(self.head_width.is_multiple_of(32) && self.head_width <= 256, "head_dim {} is not supported", self.head_width);
        ensure!(self.linear_key_width.is_multiple_of(32) && self.linear_key_width <= 512,
            "linear_key_head_dim {} is not supported", self.linear_key_width);
        ensure!(self.key_heads > 0 && self.heads.is_multiple_of(self.key_heads), "attention heads do not divide");
        ensure!(self.linear_key_heads > 0 && self.linear_value_heads.is_multiple_of(self.linear_key_heads), "linear heads do not divide");
        ensure!(self.experts <= 1024 && self.picks <= 32, "{} experts with {} picked is not supported", self.experts, self.picks);
        ensure!([self.hidden, self.index_width, self.linear_value_width].iter().all(|w| w.is_multiple_of(4)), "a width does not divide by 4");
        ensure!(self.picks > 0 && self.picks <= self.experts, "num_experts_per_tok is out of range");
        ensure!(self.rotated.is_multiple_of(2) && self.rotated <= self.index_width.min(self.head_width), "the rotary width is out of range");
        ensure!(self.index_ratio == 4, "indexer_compress_ratio {} is not supported", self.index_ratio);
        ensure!(self.gram >= 2, "ngram_size is below 2");
        Ok(())
    }
}

fn token(value: &Value) -> Result<u32> {
    value.as_u64().and_then(|id| u32::try_from(id).ok()).context("config.json has no usable eos_token_id")
}

fn vision(whole: &Value) -> Result<Vision> {
    let said = Fields(&whole["vision_config"]);
    said.require("hidden_act", "gelu_pytorch_tanh".into())?;
    said.require("in_channels", 3.into())?;
    said.require("deepstack_visual_indexes", Value::Array(Vec::new()))?;
    let places = said.count("num_position_embeddings")?;
    let vision = Vision {
        layers: said.count("depth")?,
        hidden: said.count("hidden_size")?,
        inner: said.count("intermediate_size")?,
        out: said.count("out_hidden_size")?,
        heads: said.count("num_heads")?,
        patch: said.count("patch_size")?,
        frames: said.count("temporal_patch_size")?,
        merge: said.count("spatial_merge_size")?,
        places: places.isqrt(),
        least: 65536,
        most: 1 << 20,
        token: token(&whole["image_token_id"])?,
    };
    let width = vision.hidden / vision.heads.max(1);
    ensure!(places == vision.places * vision.places && width.is_multiple_of(4) && width <= 256 && vision.inner.is_multiple_of(4)
        && [vision.merge, vision.patch, vision.frames, vision.heads].iter().all(|size| (1..=256).contains(size)),
        "the vision tower's sizes are not supported");
    Ok(vision)
}
