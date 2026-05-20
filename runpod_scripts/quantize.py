#!/usr/bin/env python3
"""
For each trained variant:
  1. Load base model in fp16
  2. Resize embeddings to match tokenizer
  3. Load LoRA from ./checkpoints_{variant}/final/
  4. merge_and_unload() → ./merged_{variant}/
  5. AWQ 4-bit quantize → ./awq_{variant}/  (continues on failure)

Expected inputs:
  tokenizer_{variant}/
  checkpoints_{variant}/final/
"""

import gc
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from notifier import notify_on_crash, send_notification

MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1",
}

# ── Merge ─────────────────────────────────────────────────────────────────────

def merge_lora(variant: str, model_id: str):
    send_notification(f"🔀 [{variant}] Merging LoRA weights")

    tok_path  = Path(f"./tokenizer_{variant}")
    lora_path = Path(f"./checkpoints_{variant}/final")
    out_path  = Path(f"./merged_{variant}")

    tokenizer = AutoTokenizer.from_pretrained(str(tok_path))

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    # Resize before loading LoRA adapter — must match training embedding size
    base_model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base_model, str(lora_path))
    model = model.merge_and_unload()

    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    send_notification(f"✅ [{variant}] Merged → {out_path}")

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

# ── AWQ ───────────────────────────────────────────────────────────────────────

def awq_quantize(variant: str):
    send_notification(f"⚗️ [{variant}] AWQ 4-bit quantization")

    merged_path = Path(f"./merged_{variant}")
    awq_path    = Path(f"./awq_{variant}")

    if not merged_path.exists():
        send_notification(f"⚠️ [{variant}] merged model not found — skipping AWQ")
        return False

    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(merged_path))
        model = AutoAWQForCausalLM.from_pretrained(
            str(merged_path),
            device_map="cuda",
            safetensors=True,
        )

        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",
        }
        model.quantize(tokenizer, quant_config=quant_config)
        model.save_quantized(str(awq_path))
        tokenizer.save_pretrained(str(awq_path))

        send_notification(f"✅ [{variant}] AWQ saved → {awq_path}")
        return True

    except Exception as e:
        # AWQ sometimes fails on custom-token models — GGUF is the primary deliverable
        send_notification(
            f"⚠️ [{variant}] AWQ failed (non-fatal): {e!r}\n"
            "Continuing — GGUF will be the primary deliverable."
        )
        # Record failure for benchmark.py to detect
        awq_path.mkdir(parents=True, exist_ok=True)
        (awq_path / "FAILED").write_text(str(e))
        return False

    finally:
        gc.collect()
        torch.cuda.empty_cache()

# ── Per-variant orchestration ─────────────────────────────────────────────────

@notify_on_crash
def process_base():
    merge_lora("base", MODEL_VARIANTS["base"])
    awq_quantize("base")


@notify_on_crash
def process_instruct():
    merge_lora("instruct", MODEL_VARIANTS["instruct"])
    awq_quantize("instruct")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    send_notification("⚙️ Quantization pipeline starting")
    process_base()
    process_instruct()
    send_notification("✅ Quantization complete — proceeding to GGUF conversion")


if __name__ == "__main__":
    main()
