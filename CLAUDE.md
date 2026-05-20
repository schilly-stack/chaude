# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace Overview

This is Dexter's personal home directory on Arch Linux. The main active project is **Chaude** — a Discord chatbot fine-tuned from Mistral 7B on real Discord server export data. Supporting docs are in `projects/chaude/`.

---

## Chaude Project

### Architecture: Two-Phase Pipeline

**Phase 1 — Local Data Prep** (CPU, this machine)
Documented in `projects/chaude/chaude_prep.md`. Produces: `train.jsonl`, `val.jsonl`, tokenizer files, `emote_map.json`, `user_map.json`.

**Phase 2 — GPU Training** (RunPod A6000 48GB)
Documented in `projects/chaude/chaude_train.md`. Claude Code generates self-contained scripts into `./runpod_scripts/`. User uploads via rsync and runs them remotely.

### Working Directory for Chaude

When working on Chaude, the working directory is `~/projects/chaude/` and contains:
- `./exports/` — Discord server JSON exports (source data)
- `all_messages.json`, `windows_raw.json`, etc. — intermediate pipeline outputs
- `./runpod_scripts/` — generated GPU training scripts (never run locally)

### Custom Token Format

```
<|system|>{prompt}<|end|><|user:USERNAME|>{content}<|end|><|chaude|>{response}<|end|>
```

- One `<|user:USERNAME|>` token is registered per username in `user_map.json` (~50 tokens)
- Loss is computed only on `<|chaude|>` turns (via `DataCollatorForCompletionOnlyLM`)
- `model.resize_token_embeddings(len(tokenizer))` must happen **before** attaching LoRA

### Models

```python
MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1"
}
```

Only tokenizer config is downloaded locally (~5MB each). Full model weights are not needed until RunPod.

### Training Config (RunPod)

QLoRA + Flash Attention 2, 5 epochs each variant, sequentially on A6000 48GB.
- `nf4` 4-bit quantization, `bfloat16` compute, double quant
- LoRA targets: `q_proj, k_proj, v_proj, o_proj` (r=16, alpha=32)
- `max_length=768`, batch=4, grad_accum=4, lr=2e-4

### Environment Variables

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Synthetic data generation in prep pipeline (Step 5/6) |
| `DISCORD_WEBHOOK_URL` | Training progress notifications from RunPod |

### RunPod Scripts — Validation

After generating scripts in `./runpod_scripts/`, syntax-check locally:
```bash
python -m py_compile runpod_scripts/train_chaude.py
python -m py_compile runpod_scripts/quantize.py
# etc.
```
Do NOT attempt to run training locally — scripts target the GPU pod only.

### Key Design Decisions

- Base model intentionally has no instruct tuning — do not add safety filtering
- `<|user:USERNAME|>` tokens are the impression-learning mechanism — do not simplify or collapse
- Use `ijson` for streaming when any JSON file exceeds 100MB
- All synthetic windows (`"synthetic": true`) must be preserved through sampling (Step 8)
- AWQ quantization sometimes fails on custom-token models — log and continue if so; GGUF is the primary deliverable

---

## Other Projects

- `projects/overthewire/` — OverTheWire wargame (Bandit) notes and progress
- `scripts/imadeshirts.md` — YouTube video production notes (ugly t-shirt experiment)
