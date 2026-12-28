"""Milestone 1 smoke test: verify Metal GPU, model loading, chat template, and memory."""

from __future__ import annotations

import argparse
import mlx.core as mx
from mlx_lm import generate, load

DEFAULT_MODELS = [
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "mlx-community/gemma-3-1b-it-4bit",
]


def smoke_test_model(repo_id: str, max_tokens: int = 40) -> None:
    print(f"\n=== {repo_id} ===")
    mx.reset_peak_memory()
    model, tokenizer = load(repo_id)

    messages = [
        {"role": "system", "content": "Return only valid JSON."},
        {"role": "user", "content": 'Respond with {"status": "ok"}.'},
    ]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        print("system_role_supported: True")
    except Exception as exc:
        print(f"system_role_supported: False ({type(exc).__name__}: {exc})")
        fallback = [
            {
                "role": "user",
                "content": f"{messages[0]['content']}\n\n{messages[1]['content']}",
            }
        ]
        prompt = tokenizer.apply_chat_template(
            fallback, tokenize=False, add_generation_prompt=True
        )

    output = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=False,
    )
    peak_gb = mx.get_peak_memory() / 1e9
    print(f"sample_output: {output!r}")
    print(f"peak_memory_gb: {peak_gb:.2f} GB")

    del model, tokenizer
    mx.clear_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test local MLX models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Hugging Face MLX model repos to test.",
    )
    parser.add_argument("--max-tokens", type=int, default=40)
    args = parser.parse_args()

    print(f"mlx={mx.__version__} | default_device={mx.default_device()}")
    for repo_id in args.models:
        smoke_test_model(repo_id, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
