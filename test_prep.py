#!/usr/bin/env python3
"""
Verify prep_pipeline.py runs end-to-end without model weights or real exports.

Usage:
    python test_prep.py            # runs pipeline in test mode, validates outputs
    python test_prep.py --keep     # don't clean up test_output/ after passing
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORKDIR = Path("./test_output")

# ── Validators ─────────────────────────────────────────────────────────────────

def check(label: str, ok: bool, detail: str = "") -> bool:
    mark   = "✓" if ok else "❌"
    suffix = f"  ({detail})" if detail else ""
    print(f"  {mark}  {label}{suffix}")
    return ok

def valid_json(path: Path, kind=None) -> tuple:
    if not path.exists():
        return False, "missing"
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        return False, f"invalid JSON — {e}"
    if kind and not isinstance(data, kind):
        return False, f"expected {kind.__name__}, got {type(data).__name__}"
    size = f"{len(data):,} items" if isinstance(data, list) else "ok"
    return True, size

def valid_jsonl(path: Path) -> tuple:
    if not path.exists():
        return False, "missing"
    lines = [ln for ln in path.read_text().strip().splitlines() if ln]
    if not lines:
        return False, "empty file"
    try:
        for ln in lines:
            json.loads(ln)
    except json.JSONDecodeError as e:
        return False, f"invalid JSONL — {e}"
    return True, f"{len(lines):,} lines"

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="Retain test_output/ after success")
    args = parser.parse_args()

    print("=" * 60)
    print("CHAUDE PREP PIPELINE — TEST HARNESS")
    print("=" * 60)
    print(f"Output dir: {WORKDIR.resolve()}\n")

    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir()

    # ── Run pipeline ──────────────────────────────────────────────────────────
    cmd = [
        sys.executable, "prep_pipeline.py",
        "--test",
        "--skip-tokenizer",
        "--workdir", str(WORKDIR),
    ]
    print(f"Running: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"\n❌ Pipeline exited with code {result.returncode}")
        sys.exit(1)

    # ── File existence & validity ─────────────────────────────────────────────
    print("\n── Output validation ──\n")
    failures = 0

    file_checks = [
        ("all_messages.json",        list,  "Step 0  — merged messages"),
        ("user_map_full.json",        dict,  "Step 1a — full user map"),
        ("suggested_users.json",      dict,  "Step 1a — suggestions"),
        ("manual_users.json",         dict,  "Step 1  — test auto-generated"),
        ("user_map.json",             dict,  "Step 1b — selected users"),
        ("user_map_val.json",         dict,  "Step 1b — val users"),
        ("emote_map.json",            dict,  "Step 2  — emote aliases"),
        ("all_messages_clean.json",   list,  "Step 3  — cleaned messages"),
        ("windows_raw.json",          list,  "Step 4+5 — raw windows"),
        ("windows_deduped.json",      list,  "Step 7  — deduped"),
        ("windows_sampled.json",      list,  "Step 8  — sampled"),
        ("local_prep_summary.json",   dict,  "Step 12 — summary"),
    ]
    for filename, kind, label in file_checks:
        ok, detail = valid_json(WORKDIR / filename, kind)
        if not check(label, ok, detail):
            failures += 1

    for filename, label in [("train.jsonl", "Step 11 — train"), ("val.jsonl", "Step 11 — val")]:
        ok, detail = valid_jsonl(WORKDIR / filename)
        if not check(label, ok, detail):
            failures += 1

    # ── Structural checks ─────────────────────────────────────────────────────
    print()
    summary_ok, _ = valid_json(WORKDIR / "local_prep_summary.json", dict)
    if summary_ok:
        summary = json.loads((WORKDIR / "local_prep_summary.json").read_text())

        dexter_syn = summary.get("synthetic_dexter", 0)
        if not check("Synthetic Dexter windows present", dexter_syn > 0, str(dexter_syn)):
            failures += 1

        train_n, val_n = summary.get("train_pairs", 0), summary.get("val_pairs", 0)
        if not check("Train and val non-empty", train_n > 0 and val_n > 0,
                     f"train={train_n}, val={val_n}"):
            failures += 1

        if train_n + val_n > 0:
            ratio = val_n / (train_n + val_n)
            if not check("Val ratio ≈ 10 %", 0.05 <= ratio <= 0.15, f"{ratio:.1%}"):
                failures += 1

        # Verify bot/deleted-user messages were filtered out
        messages = json.loads((WORKDIR / "all_messages.json").read_text())
        bot_leaked    = any(m.get("author_name", "") == "bot" for m in messages)
        deleted_leaked = any("deleted_user" in m.get("author_name", "") for m in messages)
        if not check("Bot messages filtered (Step 0)", not bot_leaked):
            failures += 1
        if not check("Deleted-user messages filtered (Step 0)", not deleted_leaked):
            failures += 1

        # Verify link-only messages were removed
        clean = json.loads((WORKDIR / "all_messages_clean.json").read_text())
        import re
        link_re = re.compile(r"^https?://\S+$")
        link_leaked = any(link_re.match(m["content"].strip()) for m in clean)
        if not check("Link-only messages cleaned (Step 3)", not link_leaked):
            failures += 1

        # Verify synthetic windows carry the synthetic flag
        windows = json.loads((WORKDIR / "windows_raw.json").read_text())
        syn_windows = [w for w in windows if w.get("synthetic")]
        all_flagged = all(w.get("source") in ("dexter", "style") for w in syn_windows)
        if not check("Synthetic windows properly sourced", all_flagged,
                     f"{len(syn_windows)} synthetic"):
            failures += 1

    # No model weights should have been downloaded
    weight_files = (
        list(WORKDIR.rglob("*.bin")) +
        list(WORKDIR.rglob("*.safetensors")) +
        list(WORKDIR.rglob("pytorch_model*"))
    )
    if not check("No model weights downloaded", len(weight_files) == 0,
                 str([str(f) for f in weight_files]) if weight_files else ""):
        failures += 1

    # ── Result ────────────────────────────────────────────────────────────────
    print()
    if failures == 0:
        print("✅  All checks passed — pipeline is ready for RunPod upload")
        if not args.keep:
            shutil.rmtree(WORKDIR)
            print(f"   (test_output/ cleaned up; use --keep to retain it)")
    else:
        print(f"❌  {failures} check(s) failed")
        print(f"   Inspect outputs in: {WORKDIR.resolve()}")
        sys.exit(1)

if __name__ == "__main__":
    main()
