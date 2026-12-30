# tiny_lora_101

Hands-on, $0 local post-training & evaluation lab on Apple Silicon (16 GB unified memory) using `mlx-lm`.

## Task (v1)
Convert messy natural-language date/time expressions paired with an explicit `anchor_datetime` (so ground truth is 100% deterministic) into strict ISO-8601 JSON.

*(v2 twists deferred until v1 completes end-to-end.)*

## Models
| Model | Peak RAM (smoke test) | Notes |
| --- | --- | --- |
| `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | ~1.00 GB | Clean JSON, stops cleanly at EOS (`system` role supported) |
| `mlx-community/gemma-3-1b-it-4bit` | ~0.82 GB | `eos_token_ids={1}` (`<eos>`) misses `<end_of_turn>` (id `106`), causing runaway output after turn end + markdown fences — must handle stop token explicitly at eval/inference |

## Environment
- Apple Silicon Mac, 16.0 GB unified memory
- `uv` + Python `>=3.12`
- `mlx==0.33.0` (`Device(gpu, 0)`), `mlx-lm==0.32.2`

## Project Layout
```text
tiny_lora_101/
├── README.md                  # Living experiment log, commands, results table
├── post_training_tiny_lora.md # Mentor guide & milestone tracker
├── pyproject.toml / uv.lock
├── configs/                   # YAML LoRA configs per model (Milestone 4)
├── data/                      # Committed train/valid/test JSONL splits (Milestone 2)
├── evals/                     # Committed baseline & LoRA JSON eval reports (Milestones 3 & 5)
├── adapters/                  # Gitignored — trained LoRA weights per model (Milestone 4)
└── scripts/
    ├── smoke_test.py          # Milestone 1: verify Metal, load, chat template, peak RAM
    ├── prompts.py             # Milestone 2: shared prompt template & output schema
    ├── generate_data.py       # Milestone 2: deterministic synthetic data + leakage-free split
    └── eval.py                # Milestone 3: zero-framework JSON validity + exact match eval
```

## Quickstart
```bash
# 1. Verify Metal GPU + cached models
uv run python scripts/smoke_test.py

# 2. Generate deterministic leakage-free dataset (200 train / 30 valid / 50 test)
uv run python scripts/generate_data.py

# 3. Run zero-shot baseline evals on held-out test set (50 rows, greedy temp=0.0)
uv run python scripts/eval.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --out evals/qwen2.5_1.5b_baseline.json
uv run python scripts/eval.py --model mlx-community/gemma-3-1b-it-4bit --out evals/gemma3_1b_baseline.json

# 4. Run local QLoRA fine-tuning (4 epochs, mask_prompt=true, rank=8, 16 layers)
uv run mlx_lm lora -c configs/qwen2.5_1.5b.yaml
uv run mlx_lm lora -c configs/gemma3_1b.yaml
```

## Training Runs (Milestone 4 — 200 Iters = 4 Epochs, `mask_prompt: true`)
| Model | Config | Trainable Params | Adapter Size | `val_loss` (iter 1 → best → iter 200) | Log |
| --- | --- | --- | --- | --- | --- |
| `Qwen2.5-1.5B-Instruct-4bit` | `configs/qwen2.5_1.5b.yaml` | `5.276M` (`0.342%`) | `20 MB` (FP32, gitignored) | `1.229 → 0.088` (iter 125) → `0.110` | `evals/qwen2.5_1.5b_train.json` |
| `gemma-3-1b-it-4bit` | `configs/gemma3_1b.yaml` | `4.014M` (`0.308%`) | `15 MB` (FP32, gitignored) | `1.932 → 0.121` (iter 200) → `0.121` | `evals/gemma3_1b_train.json` |

## Results (v1 — Held-Out Test Set, 50 Rows)
| Model | Variant | JSON Validity | Exact Match | Notes |
| --- | --- | --- | --- | --- |
| `Qwen2.5-1.5B-Instruct-4bit` | Zero-shot baseline | **92.0%** (46/50) | **22.0%** (11/50) | 35 `wrong_datetime`, 4 `markdown_fence`; `next_weekday` 0/10 (`31.4s`, `1.32 GB`) |
| `Qwen2.5-1.5B-Instruct-4bit` | LoRA | TBD | TBD | Milestone 5 |
| `gemma-3-1b-it-4bit` | Zero-shot baseline | **12.0%** (6/50) | **0.0%** (0/50) | 43 `markdown_fence`, 6 `wrong_datetime`, 1 `bad_iso_format` (`23.7s`, `1.08 GB`) |
| `gemma-3-1b-it-4bit` | LoRA | TBD | TBD | Milestone 5 |
