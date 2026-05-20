#!/usr/bin/env python3
"""
Master orchestrator — run the full Chaude pipeline on RunPod.
Run this inside screen so SSH disconnect doesn't kill it.

  screen -S chaude
  python run_all.py
  # Ctrl+A D to detach
"""

import subprocess
import sys
from pathlib import Path

from notifier import send_notification

STEPS = [
    ("Training",     ["python", "train_chaude.py"]),
    ("Quantization", ["python", "quantize.py"]),
    ("GGUF",         ["bash",   "convert_gguf.sh"]),
    ("Benchmark",    ["python", "benchmark.py"]),
    ("Summary",      ["python", "generate_summary.py"]),
]

DOWNLOAD_MANIFEST = """
=== DOWNLOAD BEFORE STOPPING POD ===

Essential:
  chaude_base_q4km.gguf
  chaude_instruct_q4km.gguf
  benchmark_results.json
  training_summary.md

Recommended:
  checkpoints_base/final/
  checkpoints_instruct/final/
  tokenizer_base/
  tokenizer_instruct/

rsync command (run from local Arch machine):
  rsync -avz --progress root@POD_IP:~/chaude/ ~/projects/chaude/downloads/
"""

def main():
    send_notification("🏁 Starting full Chaude pipeline on RunPod")

    for name, cmd in STEPS:
        send_notification(f"▶ {name}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            send_notification(
                f"✗ **{name}** failed with exit code {result.returncode}\n"
                "Pipeline halted. SSH in to investigate."
            )
            sys.exit(1)
        send_notification(f"✓ {name} complete")

    print(DOWNLOAD_MANIFEST)
    send_notification(f"🎉 Pipeline complete\n```{DOWNLOAD_MANIFEST}```")

if __name__ == "__main__":
    main()
