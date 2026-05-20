#!/usr/bin/env python3
"""
Benchmark all trained variants across quantization formats.

Measures per model:
  - Time to first token (ms)
  - Tokens/second (average over 50 tokens)
  - Total time for 50-token response
  - VRAM peak (via nvidia-smi)
  - Perplexity on val.jsonl (first 500 samples, torch models only)

Saves results to benchmark_results.json.
"""

import gc
import json
import subprocess
import time
from pathlib import Path

import torch

from notifier import send_notification

MAX_VAL_SAMPLES = 500
TARGET_TOKENS   = 50
VRAM_BUDGET_GB  = 12.0  # winner must fit here for local inference

# ── Helpers ───────────────────────────────────────────────────────────────────

def vram_peak_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return round(int(out.strip().splitlines()[0]) / 1024, 2)
    except Exception:
        return -1.0

def load_val_texts(n: int = MAX_VAL_SAMPLES) -> list:
    texts = []
    with open("val.jsonl") as f:
        for line in f:
            if len(texts) >= n:
                break
            obj = json.loads(line)
            texts.append(obj["text"])
    return texts

def get_test_prompt() -> str:
    """Pull a sample from train.jsonl, truncated just before <|chaude|>."""
    with open("train.jsonl") as f:
        for line in f:
            text = json.loads(line)["text"]
            idx = text.find("<|chaude|>")
            if idx != -1:
                return text[:idx + len("<|chaude|>")]
    return "<|system|>You are Chaude.<|end|><|user:xudes|>lmao<|end|><|chaude|>"

# ── Torch model benchmarking ──────────────────────────────────────────────────

def compute_perplexity(model, tokenizer, texts: list) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=768)
            ids = ids.to(model.device)
            out = model(ids, labels=ids)
            loss = out.loss.item()
            total_loss   += loss * ids.size(1)
            total_tokens += ids.size(1)

    avg_loss = total_loss / total_tokens if total_tokens else float("inf")
    return round(2 ** avg_loss, 4)  # perplexity in bits

def benchmark_torch(name: str, model_path: str, val_texts: list, prompt: str) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    send_notification(f"🔬 Benchmarking {name} (torch fp16)")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model.eval()

        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        # Time to first token
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(prompt_ids, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        ttft_ms = round((time.perf_counter() - t0) * 1000, 1)

        # 50-token generation speed
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(prompt_ids, max_new_tokens=TARGET_TOKENS, do_sample=False)
        torch.cuda.synchronize()
        total_s   = time.perf_counter() - t0
        new_tokens = out.size(1) - prompt_ids.size(1)
        tps        = round(new_tokens / total_s, 1) if total_s > 0 else 0

        vram = vram_peak_gb()
        ppl  = compute_perplexity(model, tokenizer, val_texts)

        result = {
            "name":          name,
            "type":          "torch",
            "ttft_ms":       ttft_ms,
            "tok_per_sec":   tps,
            "total_50tok_s": round(total_s, 2),
            "vram_gb":       vram,
            "perplexity":    ppl,
            "error":         None,
        }

    except Exception as e:
        send_notification(f"⚠️ {name} benchmark failed: {e!r}")
        result = {"name": name, "type": "torch", "error": str(e)}

    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    send_notification(f"  {name}: PPL={result.get('perplexity','?')}  "
                      f"tok/s={result.get('tok_per_sec','?')}  "
                      f"VRAM={result.get('vram_gb','?')}GB")
    return result

# ── AWQ model benchmarking ────────────────────────────────────────────────────

def benchmark_awq(name: str, model_path: str, val_texts: list, prompt: str) -> dict:
    send_notification(f"🔬 Benchmarking {name} (AWQ)")

    # Check for failure marker written by quantize.py
    if (Path(model_path) / "FAILED").exists():
        return {"name": name, "type": "awq", "error": "AWQ quantization failed"}

    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoAWQForCausalLM.from_quantized(
            model_path,
            fuse_layers=True,
            device_map="cuda",
        )
        model.eval()

        prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(prompt_ids, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        ttft_ms = round((time.perf_counter() - t0) * 1000, 1)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(prompt_ids, max_new_tokens=TARGET_TOKENS, do_sample=False)
        torch.cuda.synchronize()
        total_s   = time.perf_counter() - t0
        new_tokens = out.size(1) - prompt_ids.size(1)
        tps        = round(new_tokens / total_s, 1) if total_s > 0 else 0

        vram = vram_peak_gb()
        ppl  = compute_perplexity(model, tokenizer, val_texts)

        result = {
            "name":          name,
            "type":          "awq",
            "ttft_ms":       ttft_ms,
            "tok_per_sec":   tps,
            "total_50tok_s": round(total_s, 2),
            "vram_gb":       vram,
            "perplexity":    ppl,
            "error":         None,
        }

    except Exception as e:
        send_notification(f"⚠️ {name} AWQ benchmark failed: {e!r}")
        result = {"name": name, "type": "awq", "error": str(e)}

    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    send_notification(f"  {name}: PPL={result.get('perplexity','?')}  "
                      f"tok/s={result.get('tok_per_sec','?')}  "
                      f"VRAM={result.get('vram_gb','?')}GB")
    return result

# ── GGUF benchmarking (inference speed only via llama-cli) ───────────────────

def benchmark_gguf(name: str, gguf_path: str, prompt: str) -> dict:
    send_notification(f"🔬 Benchmarking {name} (GGUF)")

    if not Path(gguf_path).exists():
        return {"name": name, "type": "gguf", "error": f"{gguf_path} not found"}

    try:
        cli = "./llama.cpp/llama-cli"
        if not Path(cli).exists():
            return {"name": name, "type": "gguf", "error": "llama-cli not built"}

        t0 = time.perf_counter()
        result_raw = subprocess.run(
            [
                cli,
                "-m", gguf_path,
                "-p", prompt,
                "-n", str(TARGET_TOKENS),
                "--gpu-layers", "99",
                "--log-disable",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        total_s = time.perf_counter() - t0

        # Parse llama.cpp timing output from stderr
        ttft_ms  = None
        tps      = None
        for line in result_raw.stderr.splitlines():
            if "time to first token" in line.lower() or "prompt eval time" in line.lower():
                try:
                    ttft_ms = float(line.split("=")[-1].strip().split()[0])
                except Exception:
                    pass
            if "eval time" in line.lower() and "tokens per second" in line.lower():
                try:
                    tps = float(line.split(",")[-1].strip().split()[0])
                except Exception:
                    pass

        vram = vram_peak_gb()

        result = {
            "name":          name,
            "type":          "gguf",
            "ttft_ms":       ttft_ms,
            "tok_per_sec":   tps,
            "total_50tok_s": round(total_s, 2),
            "vram_gb":       vram,
            "perplexity":    None,  # use llama.cpp perplexity tool separately if needed
            "error":         None,
        }

    except subprocess.TimeoutExpired:
        result = {"name": name, "type": "gguf", "error": "timeout"}
    except Exception as e:
        result = {"name": name, "type": "gguf", "error": str(e)}

    send_notification(f"  {name}: tok/s={result.get('tok_per_sec','?')}  "
                      f"VRAM={result.get('vram_gb','?')}GB")
    return result

# ── Winner selection ──────────────────────────────────────────────────────────

def pick_winner(results: list) -> dict | None:
    """Lowest perplexity among models that fit in VRAM_BUDGET_GB."""
    candidates = [
        r for r in results
        if r.get("error") is None
        and r.get("perplexity") is not None
        and (r.get("vram_gb") or 0) <= VRAM_BUDGET_GB
    ]
    if not candidates:
        # Fall back: lowest VRAM among successful runs
        candidates = [r for r in results if r.get("error") is None]
    if not candidates:
        return None
    return min(candidates, key=lambda r: r.get("perplexity") or float("inf"))

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    send_notification("🏁 Benchmark suite starting")

    val_texts  = load_val_texts()
    prompt     = get_test_prompt()
    results    = []

    # fp16 merged models
    for variant in ("base", "instruct"):
        path = f"./merged_{variant}"
        if Path(path).exists():
            results.append(benchmark_torch(f"{variant}_fp16", path, val_texts, prompt))

    # AWQ models
    for variant in ("base", "instruct"):
        path = f"./awq_{variant}"
        if Path(path).exists():
            results.append(benchmark_awq(f"{variant}_awq", path, val_texts, prompt))

    # GGUF models
    for variant in ("base", "instruct"):
        for quant in ("q4km", "q3km"):
            gguf = f"chaude_{variant}_{quant}.gguf"
            results.append(benchmark_gguf(f"{variant}_{quant}", gguf, prompt))

    # Save results
    winner = pick_winner(results)
    output = {
        "results": results,
        "winner":  winner,
        "vram_budget_gb": VRAM_BUDGET_GB,
    }
    with open("benchmark_results.json", "w") as f:
        json.dump(output, f, indent=2)

    if winner:
        send_notification(
            f"🏆 Winner: **{winner['name']}**  "
            f"PPL={winner.get('perplexity','?')}  "
            f"tok/s={winner.get('tok_per_sec','?')}  "
            f"VRAM={winner.get('vram_gb','?')}GB"
        )
    else:
        send_notification("⚠️ No clear winner — check benchmark_results.json")

    print("Results saved to benchmark_results.json")


if __name__ == "__main__":
    main()
