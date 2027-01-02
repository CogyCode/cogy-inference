![Cogy Inference](.github/banner.jpg)

# Cogy Inference

An inference engine for Macs with Apple silicon, written in Rust and Metal. It runs Qwen4-35B-A3B and serves an OpenAI-compatible API.

Part of Cogy, CogniTech's AI agent platform. You can use it without Cogy.

Early preview: see [Limits](#limits).

## Quick start

Needs macOS 15 or later and [Rust](https://rustup.rs). Xcode is not needed.

```
pip install -U huggingface_hub
hf download CogniTechSystemsLTD/Cogy-Qwen4-35B-A3B-4bit --local-dir Cogy-Qwen4-35B-A3B-4bit
git clone https://github.com/CogyCode/cogy-inference.git
cd cogy-inference
cargo build --release
target/release/cogy-inference serve --model ../Cogy-Qwen4-35B-A3B-4bit --name qwen --context 65536 --host 127.0.0.1 --port 8080
```

```
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen", "messages": [{"role": "user", "content": "Write a haiku about gears."}]}'
```

Point any OpenAI client at `http://127.0.0.1:8080/v1`.

The model is [Cogy-Qwen4-35B-A3B-4bit](https://huggingface.co/CogniTechSystemsLTD/Cogy-Qwen4-35B-A3B-4bit), 34.7 GB. You can also [convert the official one](#convert-the-official-model) yourself.

## Speed

One coding session on an M2 Ultra (60-core GPU, 64 GB): 136 replies, 13K to 248K tokens of context, Cogy-Qwen4-35B-A3B-4bit, `--draft` and `--neural` on.

| | |
|---|---|
| Decode, average over 103,305 tokens | 103.9 tok/s |
| Decode, average of the 37 replies above 200K context | 96.6 tok/s |
| Decode, one 9,030-token reply at 151K context | 175.4 tok/s |
| Prefill, 110,623 tokens (a different chat) | 1,545 tok/s |

Speed varies with the text and drops when the Mac is short of memory.

## Options

| Option | |
|---|---|
| `--model <folder>` | The model |
| `--name <name>` | Name it is served as |
| `--context <tokens>` | Longest conversation |
| `--host <address>` `--port <port>` | Where it listens |
| `--draft <folder>` | [DFlash2 draft model](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), for faster decode |
| `--neural <folder>` | Neural Engine files, for faster prefill |
| `--loop <folder>` | [Loop adapter](#loops), which runs layers 12 to 27 two or three times. Slower per token |
| `--slots <number>` | Conversations kept in memory and answered in turns, 1 to 16. Default 1. Not with `--profiles` |
| `--memory <GB>` | Most memory for the weights and conversations together. When it is reached, the conversation idle longest is saved and freed. Default 70% of the Mac's memory |
| `--sessions <folder>` `--session-space <GB>` | Keeps conversations on the SSD across restarts. The files contain the conversations |
| `--expert-memory <GB>` | Keeps only this much of the experts in RAM and reads the rest from the SSD. Slower. Not with `--neural` |
| `--packed <file>` | Smaller weights made by `pack` |
| `--profiles <folder>` | Records which experts each kind of job uses, and loads them first. For `--expert-memory` |

### Neural Engine

Make the files once, from the same model:

```
cogy-inference neural --model <folder> --out <folder>
```

They take 2.4 GB. With `--neural`, prompts with 2,048 or more new tokens are read on the GPU and the Neural Engine at the same time. The Neural Engine uses half precision, so wording can differ slightly from a GPU-only run. The first start is slower while macOS prepares the files.

### Loops

Uses the [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) adapter by Jason Titus (MIT). `default_t2` runs the layers twice, `default_t3` three times.

```
hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "mlx/default_t3/*" --local-dir looped
```

Then start the server with `--loop looped/mlx/default_t3`.

## Convert the official model

Download [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (114 GB), including its `tokenizer-compat` folder:

```
cogy-inference convert --original <folder> --expert-bits 4 --other-bits 8 --out <folder>
```

`pack` makes a smaller weights file for `--packed`:

```
cogy-inference pack --model <folder> [--original <folder>] --expert-bits <2 to 4> [--other-bits <2 to 8>] --out <file>
```

## API

| Route | |
|---|---|
| `POST /v1/chat/completions` | Chat, whole or streamed, with tools and pictures |
| `GET /v1/models` | The model |
| `GET /health` | Loaded or not |
| `GET /status` | Version, busy or idle, slots, memory, last speeds, what the draft model and the Neural Engine did |

- Pictures are sent as `data:` URLs. Links are refused.
- `tool_choice` can be `auto` or `none`.
- Unsupported fields return a 400 naming the field.

## Security

- There is no login. Keep `--host 127.0.0.1`. On any other address, everyone who can reach the port can use the engine.
- On `127.0.0.1` it only answers requests addressed to localhost, and it always refuses web pages from other sites. Requests need `Content-Type: application/json`.
- Everyone using one engine shares its conversation cache. Do not share it between people who should not learn about each other's prompts.
- Only use model files you trust.
- Report a vulnerability privately under **Security** on this repository, not in an issue.

## Limits

- Tested on one Mac, an M2 Ultra with 64 GB.
- The 4-bit model uses about 22 GB for weights. The engine used another 5 to 13 GB in our sessions, and a conversation takes about 32 MB per 1,000 tokens.
- Conversations answered at the same time share the speed. Requests beyond `--slots` wait.
- Qwen4 mixture-of-experts models only.
- Short follow-ups in very long conversations take one to two seconds to read.
- Weights use the same packing as MLX.

## With CogyServer

CogyServer is Cogy's server. To run the engine from it, add `cogyserver-engine.json` under **Inference engines**.

## Tests

```
cargo test --release
```

They use a small random model in `tests/fixtures/tiny`, made by `tests/reference/make_tiny.py`.

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE). Source-available: free for anyone to use, change and sell, except Anthropic and its affiliates. The models have their own licences.
