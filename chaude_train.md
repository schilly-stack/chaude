# Chaude — Training Scripts (build locally, run on RunPod)

Claude Code generates all training scripts in this step **locally on Arch machine**. Then user uploads scripts + data to RunPod A6000 48GB and runs them via SSH.

No Claude Code installation needed on RunPod — scripts are self-contained Python.

---

## Context

- Working directory: local Arch machine, e.g. `~/chaude/`
- Output of `chaude_prep.md` already produced: `train.jsonl`, `val.jsonl`, `tokenizer_base/`, `tokenizer_instruct/`, etc.
- Target platform for these scripts to run on: RunPod A6000 48GB Linux pod
- Discord webhook env var: `DISCORD_WEBHOOK_URL`

---

## What Claude Code Should Produce

A folder `./runpod_scripts/` containing self-contained, ready-to-run Python scripts:

```
runpod_scripts/
├── notifier.py
├── train_chaude.py
├── quantize.py
├── convert_gguf.sh
├── benchmark.py
├── generate_summary.py
├── run_all.py
└── requirements.txt
```

Test each script lightly (syntax check via `python -m py_compile`) before declaring done. Do NOT try to actually run training — scripts only need to work on the GPU pod.

---

## Models

```python
MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1"
}
```

Train sequentially on A6000 48GB. Estimated ~16-20 hours total for both at 5 epochs each.

---

## File 1 — `notifier.py`

```python
import os
import requests
import traceback

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")

def send_notification(message: str):
    if not DISCORD_WEBHOOK_URL:
        print(f"[NO WEBHOOK] {message}")
        return
    try:
        requests.post(
            DISCORD_WEBHOOK_URL,
            json={"content": message[:1900]},
            timeout=10
        )
    except Exception:
        pass

def notify_on_crash(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            tb = traceback.format_exc()
            send_notification(f"⚠️ Crash in {func.__name__}:\n```\n{tb[-1500:]}\n```")
            raise
    return wrapper
```

---

## File 2 — `train_chaude.py`

Implement sequential training of both variants with QLoRA + Flash Attention 2.

### Config
```python
EPOCHS = 5
MAX_LENGTH = 768
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-4
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
```

### Key requirements
- Load tokenizer from `./tokenizer_{variant}/` (already has custom tokens from prep)
- Use `BitsAndBytesConfig` with `nf4` 4-bit quantization, `bfloat16` compute dtype, double quant
- Call `model.resize_token_embeddings(len(tokenizer))` BEFORE attaching LoRA — critical
- Attach LoRA with target modules `q_proj, k_proj, v_proj, o_proj`
- Use `DataCollatorForCompletionOnlyLM` with `response_template="<|chaude|>"` — loss only on Chaude tokens
- `save_strategy="epoch"`, `save_total_limit=2`
- `evaluation_strategy="epoch"`
- `attn_implementation="flash_attention_2"`
- `bf16=True`
- `warmup_steps=100`
- Notify via `send_notification()` at start, every epoch end (with losses), and completion per variant
- After each variant: `del model, trainer; torch.cuda.empty_cache()`
- Wrap each variant's training in `@notify_on_crash`
- Save final model to `./checkpoints_{variant}/final/`

---

## File 3 — `quantize.py`

For each variant:
1. Load base model in fp16
2. Resize embeddings to match tokenizer
3. Load LoRA from `./checkpoints_{variant}/final/`
4. `merge_and_unload()` → save to `./merged_{variant}/`
5. Also save tokenizer to `./merged_{variant}/`
6. AWQ 4-bit quantize → save to `./awq_{variant}/`
7. Notify on each step

Wrap each variant in `@notify_on_crash`. If AWQ fails (it sometimes does on custom-token models), log the error and continue — GGUF is the primary deliverable anyway.

---

## File 4 — `convert_gguf.sh`

```bash
#!/bin/bash
set -e

# Clone and build llama.cpp if not present
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp
    cd llama.cpp
    make LLAMA_CUDA=1 -j$(nproc)
    cd ..
fi

for variant in base instruct; do
    echo "=== Converting $variant ==="
    
    python llama.cpp/convert_hf_to_gguf.py ./merged_$variant \
        --outfile chaude_${variant}_f16.gguf
    
    ./llama.cpp/llama-quantize chaude_${variant}_f16.gguf \
        chaude_${variant}_q4km.gguf Q4_K_M
    
    ./llama.cpp/llama-quantize chaude_${variant}_f16.gguf \
        chaude_${variant}_q3km.gguf Q3_K_M
    
    echo "$variant done"
done
```

---

## File 5 — `benchmark.py`

For each combination of variant × quantization, measure:
- Time to first token (ms)
- Tokens per second average
- Total time for 50 token response
- VRAM peak via `nvidia-smi`
- Perplexity on `val.jsonl` (first 500 samples)

Test prompt for benchmarking (use a real sample from `train.jsonl` truncated at `<|chaude|>`).

Variants to benchmark:
- `merged_base` (fp16)
- `merged_instruct` (fp16)
- `awq_base` (if AWQ succeeded)
- `awq_instruct` (if AWQ succeeded)
- `chaude_base_q4km.gguf` (via llama.cpp Python bindings or subprocess)
- `chaude_instruct_q4km.gguf`
- `chaude_base_q3km.gguf`
- `chaude_instruct_q3km.gguf`

Save results to `benchmark_results.json`. Determine winner (lowest perplexity that fits in 12GB VRAM with reasonable speed). Notify.

---

## File 6 — `generate_summary.py`

Produce a standalone Markdown file `training_summary.md` containing:

```markdown
# Chaude Training Summary

## Models trained
- Mistral 7B base, 5 epochs
- Mistral 7B Instruct, 5 epochs

## Training metrics
| Variant  | Final train loss | Final eval loss | Training time |
|----------|------------------|------------------|---------------|
| base     | X.XX             | X.XX             | XX hours      |
| instruct | X.XX             | X.XX             | XX hours      |

## Benchmark results
| Variant/Quant       | First tok | Tok/s | 50tok | VRAM | PPL  |
|---------------------|-----------|-------|-------|------|------|
| base fp16           | XXX       | XX    | XX    | XX   | X.X  |
| base AWQ            | XXX       | XX    | XX    | XX   | X.X  |
| base Q4_K_M         | XXX       | XX    | XX    | XX   | X.X  |
| base Q3_K_M         | XXX       | XX    | XX    | XX   | X.X  |
| instruct fp16       | XXX       | XX    | XX    | XX   | X.X  |
| ...                 |           |       |       |      |      |

## Winner
**{variant}/{quant}** — best perplexity within 12GB VRAM budget.

## Recommended local inference
```bash
./llama-server \
  --model chaude_{winner}_q4km.gguf \
  --ctx-size 2048 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --gpu-layers 99 \
  --port 8080
```

## Files
| File | Size | Purpose |
|------|------|---------|
| chaude_base_q4km.gguf | X.XGB | Local inference (base) |
| chaude_instruct_q4km.gguf | X.XGB | Local inference (instruct) |
| ... | | |

## Cost
RunPod A6000 used XX hours × $0.33/h = $X.XX
```

Send summary to Discord webhook in chunks if over 2000 chars.

---

## File 7 — `run_all.py`

Master orchestrator:

```python
import subprocess
import sys
from notifier import send_notification

send_notification("🏁 Starting full Chaude pipeline on RunPod")

steps = [
    ("Training",     ["python", "train_chaude.py"]),
    ("Quantization", ["python", "quantize.py"]),
    ("GGUF",         ["bash", "convert_gguf.sh"]),
    ("Benchmark",    ["python", "benchmark.py"]),
    ("Summary",      ["python", "generate_summary.py"]),
]

for name, cmd in steps:
    send_notification(f"▶ {name}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        send_notification(f"✗ {name} failed with exit code {result.returncode}")
        sys.exit(1)

# Print download manifest
manifest = """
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

rsync command (from local Arch):
  rsync -avz --progress root@POD_IP:~/chaude/ ~/chaude/downloads/
"""
print(manifest)
send_notification(f"🎉 Pipeline complete\n```{manifest}```")
```

---

## File 8 — `requirements.txt`

```
transformers>=4.45.0
trl>=0.12.0
peft>=0.13.0
accelerate>=1.0.0
bitsandbytes>=0.44.0
datasets>=3.0.0
flash-attn>=2.6.0
autoawq>=0.2.6
requests
sentencepiece
protobuf
```

---

## Step 9 — User instructions (Claude Code writes these to `RUNPOD_README.md`)

Generate a separate `RUNPOD_README.md` in `./runpod_scripts/` with step-by-step instructions for the user:

```markdown
# RunPod Setup Instructions

## 1. Spin up A6000 48GB pod
- runpod.io → Deploy → RTX A6000
- Template: PyTorch 2.x
- Volume: 100GB

## 2. SSH in and create working directory
```bash
ssh root@POD_IP
mkdir -p ~/chaude && cd ~/chaude
```

## 3. Upload everything from local machine
From local Arch terminal:
```bash
rsync -avz --progress \
  ./train.jsonl ./val.jsonl \
  ./tokenizer_base ./tokenizer_instruct \
  ./tokenizer_info_base.json ./tokenizer_info_instruct.json \
  ./user_map.json ./emote_map.json \
  ./runpod_scripts/ \
  root@POD_IP:~/chaude/
```

## 4. Install dependencies on pod
```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

## 5. Set environment variable
```bash
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/..."
```

## 6. Run inside screen
```bash
screen -S chaude
python run_all.py
# Press Ctrl+A then D to detach
```

You can now close the SSH session. Watch Discord for notifications.

## 7. When pipeline complete (Discord notification will tell you)
SSH back in, verify files exist, then from local Arch:
```bash
rsync -avz --progress root@POD_IP:~/chaude/ ~/chaude/downloads/
```

## 8. Stop the pod
runpod.io → your pod → Stop. Pod is destroyed, billing stops.
```

---

## Notes

- All scripts must be self-contained — no Claude Code installation needed on pod
- Test scripts compile locally (`python -m py_compile`) before declaring done
- Custom `<|user:USERNAME|>` tokens must be preserved through all quantization
- Base model has no instruct tuning — intentional, do not add safety filtering
- Never auto-execute fixes — notifications only
- All file paths in scripts relative to working directory
