# Muse Glimmer 1.5 30B on one 24 GB GPU

Meta Muse Glimmer 1.5 30B (29.6B dense parameters including ViT-G/14 vision encoder) tested with `llama.cpp` on one NVIDIA L4 with 24 GB (`23,034 MiB` usable VRAM):
Meta's quantization-aware distilled (`QAD`) `INT4-Q4_K` build against `ggml-org` `Q4_K_M`, `DFlash-2` block-diffusion speculative decoding across five concurrency levels, `low` vs `high` reasoning effort on MMLU-Pro, and `Qwen4-35B-A3B` (`Q4_K_M` with `--moe-cache-fit`) on the same card.

Results and discussion: [Muse Glimmer 1.5 30B on a 24 GB GPU](https://www.alekseialeinikov.com/en/blog/topics/ai/muse-glimmer-1-5-30b-24gb-gpu-benchmark-vram-speed-quality).

## Result

| Setup | Correct of 400 | Tokens/s, 1 client | Tokens/s, 32 clients | Peak VRAM | System RAM |
|---|---:|---:|---:|---:|---:|
| Muse Glimmer 1.5 · Meta QAD `INT4-Q4_K` (`14.6 GiB`) | 325 | 14.5 | 108.1 | 18.6 GiB | 5.5 GiB |
| Muse Glimmer 1.5 · Meta QAD + `DFlash-2` (`Q8_0` KV) | — | 24.4 | 56.8 | 20.3 GiB | 6.5 GiB |
| Muse Glimmer 1.5 · `ggml-org` `Q4_K_M` (`17.9 GiB`) | 329 | 12.4 | 103.5 | 21.3 GiB | 6.1 GiB |
| Qwen4-35B-A3B · `Q4_K_M` (`--moe-cache-fit`, thinking off) | 305* | 46.0 | 176.7 | 21.2 GiB | 34.8 GiB |

*\*Qwen4-35B-A3B 400-question MMLU-Pro score from the deterministic `temperature=0` run in [llama-cpp-vs-vllm-benchmark](https://github.com/LF3551/llama-cpp-vs-vllm-benchmark) on the identical 400-question subset.*

- `DFlash-2` with default `F16` KV cache ran out of VRAM at `131,072` context and `32` slots on 24 GB; `-ctk q8_0 -ctv q8_0` fit in `20.3 GiB`, boosted single-client decode from `15.6` to `27.6` tokens/s (`1.77×`), stayed ahead at 4 clients (`50.3` vs `44.6`), and fell behind plain batching from 8 clients upward.
- Raising `reasoning_effort` from `low` to `high` on the first 100 MMLU-Pro questions wrote `5.5×` more output tokens (`176,142` vs `32,245`) and hit a doubled `4,096`-token limit without an answer on 13 of 100 questions (`80` vs `84` correct).

## What it measures

1. **Speed** at 1, 4, 8, 16 and 32 concurrent clients: total output tokens per second, per-client decode throughput, time to first token, VRAM footprint, system RAM RSS, GPU power draw, and startup time. Every client sends a unique ~1,800-token prompt and receives 512 tokens.
2. **Quality** on the first 400 questions of a fixed 1,000-question MMLU-Pro subset (`seed=42`, `block=20`), matching [mistral-5-nano-benchmark](https://github.com/LF3551/mistral-5-nano-benchmark) and [llama-cpp-vs-vllm-benchmark](https://github.com/LF3551/llama-cpp-vs-vllm-benchmark) question by question.

## Run

`config.json` is sized for one NVIDIA GPU with 24 GB, 50 GB of RAM and 90 GB of free disk with the CUDA toolkit installed.

```bash
chmod +x setup.sh
./setup.sh
python3 run.py
python3 report.py
```

`setup.sh` compiles `llama.cpp` at a pinned commit and downloads the GGUF checkpoints at pinned Hugging Face revisions. `run.py` skips any setup that already has a saved JSON file in `results/`.
