"""Milestone 3 & 5: Zero-framework greedy evaluator for JSON validity and exact match."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from prompts import build_messages

ROOT = Path(__file__).resolve().parent.parent


def grade(raw_output: str, expected_iso: str) -> tuple[bool, bool, str | None, str]:
    """Return (json_valid, exact_match, pred_iso, error_type)."""
    text = raw_output.strip()
    if text.startswith("```"):
        return False, False, None, "markdown_fence"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False, False, None, "invalid_json"

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"iso_datetime"}:
        return False, False, None, "bad_schema"

    pred = parsed["iso_datetime"]
    if not isinstance(pred, str) or len(pred) != 16:
        return False, False, None, "bad_iso_format"
    try:
        datetime.strptime(pred, "%Y-%m-%dT%H:%M")
    except ValueError:
        return False, False, None, "bad_iso_format"

    return True, (pred == expected_iso), pred, ("ok" if pred == expected_iso else "wrong_datetime")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MLX model on held-out date/time JSONL.")
    parser.add_argument("--model", required=True, help="HF repo id or local model path.")
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Path to write JSON eval report.")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]

    mx.reset_peak_memory()
    model, tokenizer = load(args.model, adapter_path=args.adapter_path)
    # Fix Gemma-3 instruct missing turn-stop token (<end_of_turn>, id 106)
    if "<end_of_turn>" in tokenizer.vocab:
        tokenizer.add_eos_token("<end_of_turn>")

    greedy = make_sampler(temp=0.0)
    results, cat_total, cat_exact, err_counts = [], Counter(), Counter(), Counter()
    t0 = time.perf_counter()

    for idx, row in enumerate(rows):
        meta = row["meta"]
        anchor_dt = datetime.strptime(meta["anchor_datetime"], "%Y-%m-%dT%H:%M")
        messages = build_messages(anchor_dt, meta["expression"])
        assert messages == row["messages"][:-1], f"Prompt skew detected on row {idx}!"

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        raw = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, sampler=greedy, verbose=False)
        json_ok, exact_ok, pred_iso, err_type = grade(raw, meta["expected_iso"])

        cat = meta["category"]
        cat_total[cat] += 1
        cat_exact[cat] += int(exact_ok)
        err_counts[err_type] += 1
        results.append({
            "idx": idx,
            "category": cat,
            "anchor_datetime": f"{meta['anchor_datetime']} ({meta['anchor_weekday']})",
            "expression": meta["expression"],
            "expected_iso": meta["expected_iso"],
            "pred_iso": pred_iso,
            "raw_output": raw.strip(),
            "json_valid": json_ok,
            "exact_match": exact_ok,
            "error_type": err_type,
        })

    elapsed = round(time.perf_counter() - t0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    n = len(results)
    n_json = sum(r["json_valid"] for r in results)
    n_exact = sum(r["exact_match"] for r in results)

    report = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "data": str(args.data.relative_to(ROOT) if args.data.is_relative_to(ROOT) else args.data),
        "n_examples": n,
        "json_valid": n_json,
        "json_valid_pct": round(100 * n_json / n, 1),
        "exact_match": n_exact,
        "exact_match_pct": round(100 * n_exact / n, 1),
        "error_breakdown": dict(err_counts),
        "by_category": {
            c: {"exact": cat_exact[c], "total": cat_total[c], "pct": round(100 * cat_exact[c] / cat_total[c], 1)}
            for c in sorted(cat_total)
        },
        "elapsed_sec": elapsed,
        "peak_memory_gb": peak_gb,
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Eval: {args.model} | adapter={args.adapter_path or 'NONE (baseline)'} ===")
    print(f"JSON Validity : {n_json}/{n} ({report['json_valid_pct']}%)")
    print(f"Exact Match   : {n_exact}/{n} ({report['exact_match_pct']}%)")
    print(f"Errors        : {dict(err_counts)}")
    print(f"Time / RAM    : {elapsed}s | {peak_gb} GB peak")
    print("\nBy category (exact match):")
    for c, s in report["by_category"].items():
        print(f"  {c:28s} {s['exact']:2d}/{s['total']} ({s['pct']}%)")

    failures = [r for r in results if not r["exact_match"]]
    print(f"\nSample failures (showing {min(6, len(failures))} of {len(failures)}):")
    for f in failures[:6]:
        print(f"  [{f['category']}] {f['anchor_datetime']} | {f['expression']!r}")
        print(f"    expected={f['expected_iso']} | raw={f['raw_output']!r} ({f['error_type']})")


if __name__ == "__main__":
    main()
