import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp.config import TextConfig, VisionConfig
from mlx_vlm.models.qwen4_exp.language import LanguageModel
from mlx_vlm.models.qwen4_exp.vision import VisionModel

TEXT = {
    "model_type": "qwen4_exp_text", "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 32, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
    "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "num_experts": 8,
    "num_experts_per_tok": 2, "shared_expert_intermediate_size": 64, "moe_intermediate_size": 64,
    "rms_norm_eps": 1e-6, "vocab_size": 128, "max_position_embeddings": 4096, "hc_count": 4, "hc_lowrank": 32,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"], "ple_layer_ids": [2], "ple_embed_dim": 128,
    "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 50,
    "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4, "indexer_n_heads": 16, "indexer_kv_heads": 1,
    "indexer_head_dim": 32, "indexer_budget": 8, "indexer_compress_ratio": 4, "output_gate_type": "sigmoid",
    "hidden_act": "silu", "eos_token_id": 127, "tie_word_embeddings": False, "attention_bias": False,
    "rope_parameters": {"type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25, "mrope_interleaved": True},
}
VISION = {
    "model_type": "qwen4_exp", "depth": 2, "hidden_size": 64, "intermediate_size": 96, "out_hidden_size": 64, "num_heads": 4,
    "patch_size": 4, "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3, "num_position_embeddings": 16,
    "deepstack_visual_indexes": [], "hidden_act": "gelu_pytorch_tanh",
}
IMAGE, START, END = 123, 124, 125
BITS = {"switch_mlp.down_proj": 2, "switch_mlp.up_proj": 3, "q_proj": 6, "shared_expert": 8, "block_inject": 8,
        "in_proj_a": 8, "in_proj_b": 8}


def scheme(path, module):
    if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
        return False
    width = module.weight.shape[-1]
    bits = next((b for part, b in BITS.items() if part in path), 4)
    return {"group_size": 32 if width % 64 else 64, "bits": bits}


def save_official(out, original, tokens, logits):
    folder = out / "original"
    (folder / "tokenizer-compat").mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(folder / "model.safetensors"), original)
    mx.save_safetensors(str(folder / "expected.safetensors"), {"tokens": mx.array(tokens, dtype=mx.uint32), "logits": logits})
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "qwen4_moe", "text_config": TEXT, "vision_config": VISION, "image_token_id": IMAGE}, indent=1))
    (folder / "generation_config.json").write_text(json.dumps({"eos_token_id": [126, 127], "temperature": 1.0, "top_k": 20, "top_p": 0.95}))
    for name in ("preprocessor_config.json", "LICENSE", "tokenizer_config.json", "tiktoken.model", "tokenizer-compat/tokenizer_config.json",
                 "tokenizer-compat/vocab.json", "tokenizer-compat/merges.txt"):
        (folder / name).write_text("{}")
    (folder / "tokenizer-compat/tokenizer.json").write_text((out / "tokenizer.json").read_text())
    (folder / "tokenizer-compat/chat_template.jinja").write_text((out / "chat_template.jinja").read_text())


def main(out):
    out = Path(out)
    mx.random.seed(7)
    model = LanguageModel(TextConfig(**json.loads(json.dumps(TEXT))), SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2), image_token_id=IMAGE, video_token_id=-1,
        vision_start_token_id=START))
    flat = []
    for name, value in tree_flatten(model.parameters()):
        if "layer_multipliers" in name or "ngram_heads" in name:
            flat.append((name, value))
        elif "norm" in name:
            flat.append((name, value + 0.2 * mx.random.normal(value.shape)))
        elif "A_log" in name or "dt_bias" in name:
            flat.append((name, mx.random.uniform(-1, 1, value.shape)))
        else:
            flat.append((name, mx.random.normal(value.shape) * (1.5 / value.shape[-1] ** 0.5 if value.ndim > 1 else 1)))
    model.load_weights(flat, strict=False)
    original = {}
    for name, value in tree_flatten(model.parameters()):
        if name.endswith("gate_proj.weight") and "switch_mlp" in name:
            other = dict(tree_flatten(model.parameters()))[name.replace("gate_proj", "up_proj")]
            original[name.replace("switch_mlp.gate_proj.weight", "experts.gate_up_proj")] = mx.concatenate([value, other], axis=1)
        elif name.endswith("down_proj.weight") and "switch_mlp" in name:
            original[name.replace("switch_mlp.down_proj.weight", "experts.down_proj")] = value
        elif "up_proj" not in name or "switch_mlp" not in name:
            original[name] = value
    renamed = {}
    for k, v in original.items():
        k = "model.language_model." + k.removeprefix("model.") if k.startswith("model.") else k
        if k.endswith("weight_scale"):
            continue
        if k.endswith("conv1d.weight"):
            v = v.transpose(0, 2, 1)
        renamed[k.replace("ngram_embedding.shards.", "ngram_embedding.shard_")] = v if v.dtype == mx.int64 else v.astype(mx.bfloat16)
    original = {k: mx.contiguous(v) for k, v in renamed.items()}
    plain_tokens = [int(t) for t in mx.random.randint(0, 120, (120,), key=mx.random.key(3))]
    precise = LanguageModel(model.args, model.config)
    precise.update(tree_map(lambda v: v if v.dtype == mx.int64 else v.astype(mx.bfloat16).astype(mx.float32), model.parameters()))
    precise.model.layers[1].ple.ple_embedding.ngram_embedding.weight_scale = mx.ones((1,))
    plain_logits = precise(mx.array([plain_tokens]), cache=precise.make_cache()).logits[0].astype(mx.float32)
    nn.quantize(model, class_predicate=scheme)
    low = lambda v: v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
    model.update(tree_map(low, model.parameters()))
    tower = VisionModel(VisionConfig(**{k: v for k, v in VISION.items() if k != "hidden_act"}))
    tower.update(tree_map(lambda v: (mx.random.normal(v.shape) * (1.5 / v.size ** 0.5 * v.shape[0] ** 0.5 if v.ndim > 1 else 0.3)
                                     + (0 if v.ndim > 1 else 1)).astype(mx.bfloat16), tower.parameters()))
    for k, v in tree_flatten(tower.parameters()):
        original[f"model.visual.{k}"] = mx.contiguous(v.transpose(0, 4, 1, 2, 3)) if k == "patch_embed.proj.weight" else v
    save_official(out, original, plain_tokens, plain_logits)
    weights = {f"language_model.{k}": v for k, v in tree_flatten(model.parameters())}
    weights.update({f"vision_tower.{k}": v for k, v in tree_flatten(tower.parameters())})
    mx.eval(weights)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    (out / "config.json").write_text(json.dumps(
        {"model_type": "qwen4_exp", "eos_token_id": [126, 127], "text_config": TEXT, "vision_config": VISION,
         "image_token_id": IMAGE}, indent=1))
    model.update(tree_map(lambda v: v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v,
                          model.parameters()))
    tokens = [int(t) for t in mx.random.randint(0, 120, (300,))]
    tokens[20] = 127
    whole = model(mx.array([tokens]), cache=model.make_cache()).logits[0].astype(mx.float32)
    cache = model.make_cache()
    steps = [model(mx.array([tokens[:30]]), cache=cache).logits[0]]
    for token in tokens[30:]:
        steps.append(model(mx.array([[token]]), cache=cache).logits[0])
    stepped = mx.concatenate(steps).astype(mx.float32)
    print("reference whole vs stepped", mx.abs(whole - stepped).max().item(), "range", whole.min().item(), whole.max().item())
    full = lambda v: v.astype(mx.float32) if mx.issubdtype(v.dtype, mx.floating) else v
    tower.update(tree_map(full, tower.parameters()))
    grid = mx.array([[1, 6, 4]], dtype=mx.int32)
    patches = mx.random.uniform(-1, 1, (24, 3, 1, 4, 4))
    patches = mx.concatenate([patches, patches], axis=2)
    features, _ = tower(patches.reshape(24, -1), grid)
    seen = tokens[:20] + [START] + [IMAGE] * 6 + [END] + tokens[21:60]
    embedded = model.model.embed_tokens(mx.array([seen]))
    embedded = mx.concatenate([embedded[:, :21], features[None], embedded[:, 27:]], axis=1)
    places, _ = model.get_rope_index(mx.array([seen]), grid)
    pictured = model(mx.array([seen]), inputs_embeds=embedded, position_ids=places, cache=model.make_cache()).logits[0]
    mx.save_safetensors(str(out / "expected_image.safetensors"), {
        "patches": mx.contiguous(patches.transpose(0, 2, 3, 4, 1).reshape(24, -1)), "features": features.astype(mx.float32),
        "tokens": mx.array(seen, dtype=mx.uint32), "logits": pictured.astype(mx.float32),
        "places": mx.contiguous(places[:, 0].T).astype(mx.uint32)})
    mx.save_safetensors(str(out / "expected.safetensors"), {"tokens": mx.array(tokens, dtype=mx.uint32), "logits": whole})


main(sys.argv[1])
