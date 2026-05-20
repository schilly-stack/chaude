#!/usr/bin/env python3
"""
Reads training logs and benchmark results, produces training_summary.md,
and posts it to Discord in chunks.
"""

import json
import math
from pathlib import Path

from notifier import send_notification

RUNPOD_HOURLY_RATE = 0.33

# ── Loaders ───────────────────────────────────────────────────────────────────

def load_json(path: str) -> dict | list | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None

def load_epoch_logs(variant: str) -> list:
    data = load_json(f"./checkpoints_{variant}/epoch_logs.json")
    return data if isinstance(data, list) else []

def final_metrics(logs: list) -> tuple:
    if not logs:
        return None, None, None
    last = logs[-1]
    return (
        last.get("train_loss"),
        last.get("eval_loss"),
        last.get("elapsed_hours"),
    )

def gguf_size_gb(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return "?"
    return f"{p.stat().st_size / (1024 ** 3):.1f}GB"

# ── Markdown builder ──────────────────────────────────────────────────────────

def build_summary() -> str:
    bench_data = load_json("benchmark_results.json") or {}
    results    = bench_data.get("results", [])
    winner     = bench_data.get("winner")

    # Training metrics table
    train_rows = []
    total_hours = 0.0
    for variant in ("base", "instruct"):
        logs = load_epoch_logs(variant)
        tl, el, hours = final_metrics(logs)
        tl_s    = f"{tl:.4f}" if tl    is not None else "?"
        el_s    = f"{el:.4f}" if el    is not None else "?"
        hours_s = f"{hours:.1f}h" if hours is not None else "?"
        if hours:
            total_hours += hours
        train_rows.append(f"| {variant:<8} | {tl_s:<16} | {el_s:<16} | {hours_s:<13} |")

    # Benchmark results table
    bench_rows = []
    result_by_name = {r["name"]: r for r in results}
    bench_order = [
        ("base_fp16",     "base fp16"),
        ("base_awq",      "base AWQ"),
        ("base_q4km",     "base Q4_K_M"),
        ("base_q3km",     "base Q3_K_M"),
        ("instruct_fp16", "instruct fp16"),
        ("instruct_awq",  "instruct AWQ"),
        ("instruct_q4km", "instruct Q4_K_M"),
        ("instruct_q3km", "instruct Q3_K_M"),
    ]
    for key, label in bench_order:
        r = result_by_name.get(key, {})
        if r.get("error"):
            bench_rows.append(f"| {label:<20} | — | — | — | — | error: {r['error'][:40]} |")
            continue
        ttft  = f"{r.get('ttft_ms','?')}"
        tps   = f"{r.get('tok_per_sec','?')}"
        tot   = f"{r.get('total_50tok_s','?')}"
        vram  = f"{r.get('vram_gb','?')}"
        ppl   = f"{r.get('perplexity','?')}"
        bench_rows.append(f"| {label:<20} | {ttft:<9} | {tps:<5} | {tot:<5} | {vram:<4} | {ppl:<5} |")

    # Winner section
    if winner and not winner.get("error"):
        wname  = winner["name"]
        gguf_candidate = f"chaude_{wname.replace('_q4km','').replace('_q3km','')}_q4km.gguf"
        winner_section = f"""
## Winner

**{wname}** — best perplexity within 12 GB VRAM budget.

## Recommended local inference

```bash
./llama-server \\
  --model chaude_{wname}_q4km.gguf \\
  --ctx-size 2048 \\
  --cache-type-k q8_0 \\
  --cache-type-v q8_0 \\
  --gpu-layers 99 \\
  --port 8080
```
"""
    else:
        winner_section = "\n## Winner\n\nNo clear winner determined — review benchmark_results.json.\n"

    # Files table
    file_entries = []
    for variant in ("base", "instruct"):
        for quant in ("q4km", "q3km"):
            fname = f"chaude_{variant}_{quant}.gguf"
            size  = gguf_size_gb(fname)
            file_entries.append(f"| {fname:<38} | {size:<6} | Local inference |")
        fname = f"merged_{variant}/"
        p     = Path(fname)
        if p.exists():
            file_entries.append(f"| {fname:<38} | fp16   | Full model for further fine-tuning |")
        fname = f"awq_{variant}/"
        if Path(fname).exists() and not (Path(fname) / "FAILED").exists():
            file_entries.append(f"| {fname:<38} | 4-bit  | AWQ quantized |")

    cost = round(total_hours * RUNPOD_HOURLY_RATE, 2) if total_hours else "?"

    md = f"""# Chaude Training Summary

## Models trained

- Mistral 7B base, 5 epochs
- Mistral 7B Instruct, 5 epochs

## Training metrics

| Variant  | Final train loss | Final eval loss  | Training time |
|----------|------------------|------------------|---------------|
{chr(10).join(train_rows)}

## Benchmark results

| Variant/Quant        | First tok | Tok/s | 50tok | VRAM | PPL   |
|----------------------|-----------|-------|-------|------|-------|
{chr(10).join(bench_rows)}
{winner_section}
## Output files

| File                                   | Size   | Purpose |
|----------------------------------------|--------|---------|
{chr(10).join(file_entries) if file_entries else "| (none found) | | |"}

## Cost

RunPod A6000: {total_hours:.1f}h × ${RUNPOD_HOURLY_RATE}/h = **${cost}**
"""
    return md.strip()

# ── Discord chunking ──────────────────────────────────────────────────────────

def post_in_chunks(text: str, chunk_size: int = 1900):
    lines  = text.splitlines(keepends=True)
    chunk  = ""
    for line in lines:
        if len(chunk) + len(line) > chunk_size:
            send_notification(chunk)
            chunk = ""
        chunk += line
    if chunk:
        send_notification(chunk)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    summary = build_summary()
    Path("training_summary.md").write_text(summary)
    print(summary)
    print("\nSaved to training_summary.md")
    post_in_chunks(f"📋 Training Summary\n\n{summary}")


if __name__ == "__main__":
    main()
