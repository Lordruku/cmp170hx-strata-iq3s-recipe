#!/usr/bin/env python3
"""Reproducible OpenAI-compatible benchmark harness for Strata IQ3_S on CMP 170HX.

Zero external dependencies (Python 3.10+ standard library only).
Measures throughput across the four core workloads reported in this repository:
  1. c_code    (256 tokens, greedy, reasoning_effort=none)
  2. py_code   (256 tokens, greedy, reasoning_effort=none)
  3. ru_text   (256 tokens, greedy, reasoning_effort=none, tests Cyrillic MTP vocab)
  4. think_hi  (256 tokens, greedy, reasoning_effort=high)
Plus an optional ~7K-token cold prefill + decode suite (--with-prefill).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


DEFAULT_SUITES: list[dict[str, Any]] = [
    {
        "id": "c_code",
        "label": "C Systems Code (256 tok)",
        "max_tokens": 256,
        "effort": "none",
        "prompt": (
            "Write a clean, self-contained C11 implementation of a lock-free "
            "single-producer single-consumer (SPSC) ring buffer using <stdatomic.h> "
            "with cache-line padding, power-of-two masking, acquire/release memory "
            "ordering, and a minimal test harness."
        ),
    },
    {
        "id": "py_code",
        "label": "Python Code (256 tok)",
        "max_tokens": 256,
        "effort": "none",
        "prompt": (
            "Write a complete Python 3.12 implementation of a shared-memory ring "
            "buffer using multiprocessing.shared_memory, including typed Producer "
            "and Consumer classes, struct header packing, and docstrings."
        ),
    },
    {
        "id": "ru_text",
        "label": "Russian Technical Prose (256 tok)",
        "max_tokens": 256,
        "effort": "none",
        "prompt": (
            "Подробно объясни на русском языке архитектуру современных MoE-трансформеров "
            "с гибридным вниманием Gated DeltaNet и спекулятивным декодированием MTP. "
            "Приведи ключевые формулы и объясни роль кэширования экспертов в HBM2e."
        ),
    },
    {
        "id": "think_hi",
        "label": "Reasoning <think> high (256 tok)",
        "max_tokens": 256,
        "effort": "high",
        "prompt": (
            "Prove rigorously why an 80-block CUDA kernel with 1 block/SM occupancy "
            "suffers severe tail-wave inefficiency on a 70-SM GA100 GPU, and derive "
            "the theoretical wave utilization ratio compared to a 140-block or 70-block grid."
        ),
    },
]


@dataclass
class SuiteResult:
    suite_id: str
    label: str
    run_index: int
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    overall_toks_per_sec: float
    reported_decode_toks_per_sec: float | None
    reported_prefill_toks_per_sec: float | None
    timings: dict[str, Any]


def send_chat_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    effort: str,
    timeout: int,
) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed = time.perf_counter() - t0
    return json.loads(raw), elapsed


def extract_rate(timings: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        val = timings.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return round(float(val), 2)
    return None


def build_prefill_prompt(run_nonce: str | None = None) -> str:
    paragraph = (
        "In high-bandwidth GPU inference for sparse Mixture-of-Experts transformers, "
        "keeping all routed experts resident in HBM2e eliminates PCIe transfer stalls "
        "and enables zero-doorbell CUDA graph replay across speculative verification windows. "
    )
    # 155 sections (~4,800 words / ~7,000 tokens in Qwen BPE)
    prefix = f"[Benchmark Run Nonce: {run_nonce}]\n" if run_nonce else ""
    long_doc = "\n".join(f"Section {i:03d}: {paragraph}" for i in range(1, 156))
    return (
        f"{prefix}Analyze the following technical specification:\n\n{long_doc}\n\n"
        "Summarize the three primary memory-hierarchy bottlenecks in five bullet points."
    )


def build_prefill_suite() -> dict[str, Any]:
    return {
        "id": "prefill_7k",
        "label": "7K-Token Prefill + 256 tok Decode",
        "max_tokens": 256,
        "effort": "none",
        "prompt": build_prefill_prompt(),
        "bust_prefix_cache": True,
    }


def write_report(path: str, args: argparse.Namespace, results: list[SuiteResult], error: str | None = None) -> None:
    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "temperature": args.temperature,
        "runs": args.runs,
        "with_prefill": args.with_prefill,
        "cache_bust_prefill": not args.no_cache_bust,
        "results": [asdict(r) for r in results],
    }
    if error:
        payload["error"] = error
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark a Strata OpenAI-compatible server on C, Python, Russian, and <think> workloads."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:5000",
        help="Base URL of the Strata server (default: http://127.0.0.1:5000)",
    )
    parser.add_argument(
        "--model",
        default="qwen3.8-flash-next-iq3_s",
        help="Model name exposed by Strata (default: qwen3.8-flash-next-iq3_s)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=2,
        help="Measured runs per suite after warmup (default: 2)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic greedy)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-request HTTP timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--with-prefill",
        action="store_true",
        help="Also run the ~7K-token cold prefill + decode suite",
    )
    parser.add_argument(
        "--no-cache-bust",
        action="store_true",
        help="Do not prepend a per-run nonce to prefill_7k (allows prompt-cache hits on runs > 1)",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip the initial CUDA graph warmup request",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write full JSON benchmark results",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    suites = list(DEFAULT_SUITES)
    if args.with_prefill:
        suites.append(build_prefill_suite())

    if not args.skip_warmup:
        print(f"[warmup] Warming CUDA graphs on {args.base_url} ({args.model})...")
        try:
            send_chat_request(
                args.base_url,
                args.model,
                "Write a 5-line C hello world program.",
                max_tokens=64,
                temperature=0.0,
                effort="none",
                timeout=args.timeout,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"ERROR: Could not reach {args.base_url}: {exc}", file=sys.stderr)
            return 1

    results: list[SuiteResult] = []
    print()
    print(
        f"{'Suite':<34} {'Run':>3} {'Prompt':>7} {'Comp':>6} {'Wall(s)':>8} "
        f"{'Wall tok/s':>10} {'Decode tok/s':>12} {'Prefill tok/s':>13}"
    )
    print("-" * 101)

    for suite in suites:
        for run_idx in range(1, args.runs + 1):
            prompt = suite["prompt"]
            if suite.get("bust_prefix_cache") and not args.no_cache_bust:
                prompt = build_prefill_prompt(f"{int(time.time())}-{run_idx}")
            try:
                data, wall = send_chat_request(
                    args.base_url,
                    args.model,
                    prompt,
                    max_tokens=suite["max_tokens"],
                    temperature=args.temperature,
                    effort=suite["effort"],
                    timeout=args.timeout,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                err_msg = f"Suite {suite['id']} run {run_idx} failed: {exc}"
                print(f"ERROR: {err_msg}", file=sys.stderr)
                if args.output:
                    write_report(args.output, args, results, error=err_msg)
                    print(f"Flushed partial results to {args.output}", file=sys.stderr)
                return 1

            usage = data.get("usage", {})
            timings = data.get("timings", {}) or {}
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
            wall_tps = round(ct / wall, 2) if wall > 0 else 0.0
            dec_tps = extract_rate(
                timings,
                ("predicted_per_second", "decode_tok_s", "tokens_per_second", "eval_tok_s"),
            )
            pf_tps = extract_rate(
                timings,
                ("prompt_per_second", "prefill_tok_s"),
            )
            rec = SuiteResult(
                suite_id=suite["id"],
                label=suite["label"],
                run_index=run_idx,
                prompt_tokens=pt,
                completion_tokens=ct,
                wall_seconds=round(wall, 3),
                overall_toks_per_sec=wall_tps,
                reported_decode_toks_per_sec=dec_tps,
                reported_prefill_toks_per_sec=pf_tps,
                timings=timings,
            )
            results.append(rec)
            dec_str = f"{dec_tps:.1f}" if dec_tps is not None else "n/a"
            pf_str = f"{pf_tps:.1f}" if pf_tps is not None else "n/a"
            print(
                f"{suite['label']:<34} {run_idx:>3} {pt:>7} {ct:>6} {wall:>8.2f} "
                f"{wall_tps:>10.1f} {dec_str:>12} {pf_str:>13}"
            )

    if args.output:
        write_report(args.output, args, results)
        print(f"\nSaved benchmark report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
