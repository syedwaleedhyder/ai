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
```

## Results (v1 — Held-Out Test Set)
| Model | Variant | JSON Validity | Exact Match | Notes |
| --- | --- | --- | --- | --- |
| `Qwen2.5-1.5B-Instruct-4bit` | Zero-shot baseline | TBD | TBD | Milestone 3 |
| `Qwen2.5-1.5B-Instruct-4bit` | LoRA | TBD | TBD | Milestone 5 |
| `gemma-3-1b-it-4bit` | Zero-shot baseline | TBD | TBD | Milestone 3 |
| `gemma-3-1b-it-4bit` | LoRA | TBD | TBD | Milestone 5 |
