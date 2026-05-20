#!/usr/bin/env python3
"""
QLoRA fine-tuning of both Mistral-7B variants on Chaude training data.
Runs sequentially on A6000 48GB. Estimated ~16-20 hours for 5 epochs each.

Expected inputs (relative to working directory):
  train.jsonl, val.jsonl
  tokenizer_base/, tokenizer_instruct/
"""

import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
    TrainerState,
    TrainerControl,
    TrainingArguments,
)
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

from notifier import notify_on_crash, send_notification

# ── Config ────────────────────────────────────────────────────────────────────

EPOCHS        = 5
MAX_LENGTH    = 768
BATCH_SIZE    = 4
GRAD_ACCUM    = 4
LR            = 2e-4
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05
WARMUP_STEPS  = 100

MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1",
}

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# ── Epoch logging callback ────────────────────────────────────────────────────

class EpochLogger(TrainerCallback):
    def __init__(self, variant: str, start_time: float):
        self.variant    = variant
        self.start_time = start_time
        self.logs: list = []

    def on_evaluate(self, args, state: TrainerState, control: TrainerControl,
                    metrics=None, **kwargs):
        if not metrics:
            return

        epoch = round(state.epoch or 0)

        # Pull the most recent training loss from log history
        train_loss = next(
            (e["loss"] for e in reversed(state.log_history) if "loss" in e),
            None,
        )
        eval_loss = metrics.get("eval_loss")
        elapsed_h = (time.time() - self.start_time) / 3600

        entry = {
            "epoch":         epoch,
            "train_loss":    round(float(train_loss), 4) if train_loss is not None else None,
            "eval_loss":     round(float(eval_loss), 4)  if eval_loss  is not None else None,
            "elapsed_hours": round(elapsed_h, 2),
        }
        self.logs.append(entry)

        tl = f"{train_loss:.4f}" if train_loss is not None else "?"
        el = f"{eval_loss:.4f}"  if eval_loss  is not None else "?"
        send_notification(
            f"📊 [{self.variant}] epoch {epoch}/{EPOCHS}  "
            f"train_loss={tl}  eval_loss={el}  ({elapsed_h:.1f}h elapsed)"
        )

# ── Training ──────────────────────────────────────────────────────────────────

def train_variant(variant: str, model_id: str, dataset):
    send_notification(f"▶ [{variant}] Starting training — {model_id}")
    start = time.time()

    tok_dir = Path(f"./tokenizer_{variant}")
    out_dir = Path(f"./checkpoints_{variant}")
    final_dir = out_dir / "final"

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )

    # Resize BEFORE LoRA — critical for custom token embeddings
    model.resize_token_embeddings(len(tokenizer))
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Loss only on <|chaude|> tokens
    response_token_ids = tokenizer.encode("<|chaude|>", add_special_tokens=False)
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_token_ids,
        tokenizer=tokenizer,
    )

    epoch_logger = EpochLogger(variant, start)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        bf16=True,
        warmup_steps=WARMUP_STEPS,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch",
        logging_steps=20,
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,
        optim="paged_adamw_8bit",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        max_seq_length=MAX_LENGTH,
        dataset_text_field="text",
        callbacks=[epoch_logger],
    )

    trainer.train()
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    elapsed_h = (time.time() - start) / 3600
    send_notification(
        f"✅ [{variant}] Training complete in {elapsed_h:.1f}h  "
        f"→ {final_dir}"
    )

    # Persist epoch logs for generate_summary.py
    logs_path = out_dir / "epoch_logs.json"
    with open(logs_path, "w") as f:
        json.dump(epoch_logger.logs, f, indent=2)

    return epoch_logger.logs


@notify_on_crash
def train_base(dataset):
    return train_variant("base", MODEL_VARIANTS["base"], dataset)


@notify_on_crash
def train_instruct(dataset):
    return train_variant("instruct", MODEL_VARIANTS["instruct"], dataset)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    send_notification("🏋️ Chaude training started — loading dataset")

    dataset = load_dataset(
        "json",
        data_files={"train": "train.jsonl", "validation": "val.jsonl"},
    )
    print(f"Dataset: {len(dataset['train'])} train, {len(dataset['validation'])} val")

    # Train base variant
    train_base(dataset)
    torch.cuda.empty_cache()

    # Train instruct variant
    train_instruct(dataset)
    torch.cuda.empty_cache()

    send_notification("🎉 Both variants trained — proceeding to quantization")


if __name__ == "__main__":
    main()
