# RunPod Setup Instructions

## 1. Spin up A6000 48 GB pod

- runpod.io → Deploy → RTX A6000
- Template: **PyTorch 2.x**
- Volume: **100 GB**

## 2. SSH in and create working directory

```bash
ssh root@POD_IP
mkdir -p ~/chaude && cd ~/chaude
```

## 3. Upload everything from local machine

Run this from your local Arch terminal (`~/projects/chaude/`):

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
cd ~/chaude
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

`flash-attn` takes ~10 minutes to compile — this is normal.

## 5. Set Discord webhook environment variable

```bash
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/YOUR_ID/YOUR_TOKEN"
```

Add to `~/.bashrc` to persist across reconnects:

```bash
echo 'export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/..."' >> ~/.bashrc
```

## 6. Run inside screen

```bash
screen -S chaude
python run_all.py
```

Press **Ctrl+A then D** to detach. You can now close the SSH session.
Discord will send progress notifications throughout training (~16-20 hours).

To reattach later:

```bash
ssh root@POD_IP
screen -r chaude
```

## 7. When pipeline completes (Discord will notify you)

SSH back in, verify the key output files exist:

```bash
ls -lh chaude_base_q4km.gguf chaude_instruct_q4km.gguf
cat training_summary.md
```

Then download everything from local Arch:

```bash
rsync -avz --progress root@POD_IP:~/chaude/ ~/projects/chaude/downloads/
```

## 8. Stop the pod

runpod.io → your pod → **Stop**. The pod is destroyed and billing stops.

---

## Expected outputs

| File | Description |
|------|-------------|
| `chaude_base_q4km.gguf` | Primary deliverable — base variant, Q4_K_M |
| `chaude_instruct_q4km.gguf` | Primary deliverable — instruct variant, Q4_K_M |
| `chaude_*_q3km.gguf` | Smaller/faster fallback quantization |
| `merged_base/`, `merged_instruct/` | fp16 merged models (for further fine-tuning) |
| `awq_base/`, `awq_instruct/` | AWQ 4-bit (may fail — non-critical) |
| `benchmark_results.json` | All benchmark numbers |
| `training_summary.md` | Human-readable summary with winner recommendation |

## Troubleshooting

**Flash-attn install fails:** Make sure you're on the PyTorch 2.x template and CUDA 12.x. Try `pip install flash-attn==2.6.3 --no-build-isolation`.

**OOM during training:** Reduce `BATCH_SIZE` to 2 in `train_chaude.py` and double `GRAD_ACCUM` to 8 to keep effective batch the same.

**AWQ fails:** Expected on custom-token models — the script logs and continues. GGUF is the primary deliverable.

**Screen session died:** Check `/tmp/screen-*.log` or rerun from the failed step using `--from-step` if you add that flag to individual scripts.
