# Chaude — Local Data Prep Pipeline

Run this entire pipeline on local Arch machine. No GPU needed — pure CPU work.

Output: `train.jsonl`, `val.jsonl`, tokenizer files, emote map, user map.
These will be uploaded to RunPod for training (see `chaude_train.md`).

---

## Context

- Working directory contains `./exports/` — Discord server JSON exports (all channels, all users)
- Goal: produce final training data and tokenizer files ready for RunPod upload
- Anthropic API key: environment variable `ANTHROPIC_API_KEY` (for synthetic data generation)
- Dexter (creator) user ID: `140760771565977601`, username `dexterxx`

---

## Models (for tokenizer prep only)

- `mistralai/Mistral-7B-v0.1` — base
- `mistralai/Mistral-7B-Instruct-v0.1` — instruct

Both tokenizers are prepared locally. No model weights downloaded — tokenizer config only.

---

## Custom Token Format

```
<|system|>{prompt}<|end|><|user:USERNAME|>{content}<|end|><|chaude|>{response}<|end|>
```

Special tokens:
- `<|system|>`, `<|chaude|>`, `<|end|>` — static
- `<|user:USERNAME|>` — one per username from `user_map.json`

---

## System Prompt (final, baked into all training data)

```
You are Chaude, a chaotic Discord bot born from The Manga Shelf. Dexter (<@140760771565977601>) is your creator. Short replies. Chaos encouraged. Emotes:[ph=123,cj=456,kek=789]
```

Target under 100 tokens. Emote IDs are placeholders — Step 2 injects the real compressed map.

---

## Step 0 — Load and merge all exports

- Recursively load all `.json` files from `./exports/`
- For each file, extract `channel_id` from channel metadata at top of file
- For each message, keep: `id`, `content`, `timestamp`, `channel_id`, `author_id`, `author_name`
- Skip bots (`msg["author"]["isBot"] == true`)
- Skip deleted users — `author_name` matching `r"^deleted_user_\d+$"` or `author_name == "Deleted User"`
- Skip empty content after strip
- Sort by snowflake ID (chronological)
- Save merged list to `all_messages.json`
- Print: total messages, unique users, unique channels, date range, deleted users skipped count

Use `ijson` for streaming if any export file exceeds 100MB.

---

## Step 1 — Build user map and select users

**Two-pass design:** First pass discovers top users and outputs a suggestion file. User edits the suggestion file with their picks. Second pass uses the curated list.

### First pass (no `manual_users.json` exists):
- Count messages per user across all messages
- **Filter out deleted users:** skip users where `author_name` matches `r"^deleted_user_\d+$"` or equals `"Deleted User"`
- Save full `user_map_full.json`: `{"author_name": {"id": "...", "count": N}}`
- Save top 50 users by count to `suggested_users.json`:
```json
{
  "mode": "top_n_plus_required",
  "top_n": 50,
  "required": [],
  "_suggested_top_50": [
    {"username": "xudes", "id": "...", "count": 1234},
    {"username": "cha___99", "id": "...", "count": 987},
    ...
  ],
  "_comment": "Copy this file to manual_users.json and edit. Set 'top_n' to how many top users to include. Add usernames to 'required' to force-include them even if not in top N. Then re-run."
}
```
- Print clear message: `"⏸ First pass complete. Edit suggested_users.json → save as manual_users.json → re-run pipeline."`
- Exit the pipeline (do not continue to Step 2)

### Second pass (`manual_users.json` exists):
- Load `manual_users.json`
- Determine final user list based on `mode`:
  - If `mode == "top_n_plus_required"`: take top `top_n` users by count + all usernames in `required` (deduplicated)
  - If `mode == "manual_only"`: use only `required` list, ignore `top_n`
- Verify Dexter (`dexterxx`) is in the final list — if not, append automatically and warn
- Save final list → `user_map.json` (train set)
- All remaining active non-deleted users → `user_map_val.json` (val set)
- Print: mode used, total users selected, which were added via `required`
- Print top 50 users for reference

---

## Step 2 — Build and compress emote map

- Scan all messages for `<a?:(\w+):(\d+)>`
- Count occurrences per emote
- Keep top 30 emotes by frequency
- Generate 2-3 character aliases for each (e.g. `pepehands` → `ph`, `catjam` → `cj`)
- Aliases must be unique and not collide with common English words
- Save `emote_map.json`:
```json
{
  "ph": {"name": "pepehands", "id": "123456"},
  "cj": {"name": "catjam", "id": "789012"}
}
```
- Save `emote_map_compressed.txt` — string injected into system prompt:
```
[ph=123456,cj=789012,kek=111213]
```
- Print: total emotes scanned, top 30 selected, system prompt token cost

In all training data (Step 4 onward), replace `<:pepehands:123456>` with `<:ph:123456>` etc.

---

## Step 3 — Clean and filter messages

Remove:
- Messages where content is only a link (`http`/`https` with no other text)
- Messages where content is empty after stripping
- Messages under 2 characters after stripping

Keep:
- Messages with `<@user_id>` mentions
- Messages with `<:emote:id>` custom emotes (after Step 2 compression)
- Messages with mixed content + links

Log removal reasons and counts. Save to `all_messages_clean.json`.

---

## Step 4 — Build conversation windows (top 50 users only)

For each message **authored by a top 50 user** in chronological order:
1. Take sliding window of 6 messages before it as context
2. Current message is target response (used as `<|chaude|>` turn)
3. Build multi-turn sequence using custom token format
4. Each turn uses `<|user:USERNAME|>` with actual username

Example output:
```
<|system|>You are Chaude, a chaotic Discord bot born from The Manga Shelf. Dexter (<@140760771565977601>) is your creator. Short replies. Chaos encouraged. Emotes:[ph=123,cj=456]<|end|><|user:xudes|>when is the chapter out<|end|><|user:cha___99|>bro its been weeks<|end|><|chaude|>?20<|end|>
```

Rules:
- Merge consecutive messages from same user into one turn (join with `\n`)
- Skip windows where all 6 context messages are from same user (monologue)
- Skip windows where target message is empty after cleaning
- System prompt is constant across all windows
- Save windows to `windows_raw.json`

---

## Step 5 — Synthetic Dexter knowledge

Generate 80 synthetic windows baking "Dexter is your creator" into weights, not just system prompt.

Use Claude API (`claude-sonnet-4-20250514`):

```python
import anthropic
import random
client = anthropic.Anthropic()

# Sample 30 real Chaude responses to show actual style
real_samples = random.sample(
    [w["chaude_response"] for w in windows], 30
)

prompt = f"""These are real Discord messages we want to imitate the style of:

{chr(10).join(f"- {s}" for s in real_samples)}

Generate 80 short Discord conversation pairs about Chaude's creator Dexter (Discord username: dexterxx, user ID: 140760771565977601).
Match the style above exactly — casual, short, often with typos or slang.
Some should reference <@140760771565977601> directly.
Vary scenarios:
- People asking who made Chaude
- People insulting Chaude (it defends Dexter)
- Dexter mentioned in passing
- Chaude bragging about being made by Dexter
- Casual references mid-conversation

Output ONLY a JSON array with this shape:
[{{"context": [{{"user": "username", "content": "message"}}], "chaude": "response"}}, ...]
"""
```

Convert each generated example into custom token format. Append to `windows_raw.json`. Mark synthetic with `"synthetic": true`.

---

## Step 6 — Synthetic style augmentation (optional)

If total windows < 150,000 after Step 4 + 5, generate more in server style:
- Sample 50 real windows as few-shot examples
- Ask Claude to generate 200-500 more in identical style
- Mix at max 20% synthetic ratio
- Mark with `"synthetic": true`

If real data > 150k windows, skip this step.

---

## Step 7 — Deduplicate

- Count occurrences of each unique `<|chaude|>` response
- Cap identical responses at `max_occurrences=5` (configurable)
- Log how many removed
- Save to `windows_deduped.json`

---

## Step 8 — Sample down to target size

- Target: `MAX_TRAINING_WINDOWS = 200_000` (configurable)
- If total > target, random sample with `seed=42`
- **Preserve all synthetic Dexter windows** — never sample those out
- Save to `windows_sampled.json`
- Print: original count, sampled count, synthetic preserved

---

## Step 9 — Register special tokens (per model variant)

Run for both variants:

```python
MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1"
}
```

For each variant:
- Download tokenizer only (not full model weights — saves bandwidth)
- Register: `<|system|>`, `<|chaude|>`, `<|end|>`
- Register one `<|user:USERNAME|>` per username in `user_map.json` (50 tokens)
- Verify all tokens get unique IDs (not UNK)
- Save tokenizer to `./tokenizer_{variant}/`
- Save `tokenizer_info_{variant}.json` with all token IDs

---

## Step 10 — Tokenize and validate length

Per variant:
- Tokenize all windows from `windows_sampled.json`
- Filter windows exceeding `max_length=768` tokens
- Print length distribution: min, max, mean, median, p95
- Save tokenized data to `./tokenized_{variant}.arrow` (HuggingFace datasets format)

---

## Step 11 — Train/val split

- Shuffle with `seed=42`
- 90/10 split
- Save as `train.jsonl` and `val.jsonl` (one JSON object per line, field `text`)
- Same split for both variants for fair comparison
- Print counts

---

## Step 12 — Local prep summary

Save a summary to `local_prep_summary.json`:

```json
{
  "total_raw_messages": 0,
  "unique_users": 0,
  "top_50_message_share": 0.0,
  "windows_after_step_4": 0,
  "synthetic_dexter": 80,
  "synthetic_style_aug": 0,
  "windows_after_dedup": 0,
  "windows_after_sampling": 0,
  "train_pairs": 0,
  "val_pairs": 0,
  "max_length_filtered": 0,
  "date_range": ["YYYY-MM-DD", "YYYY-MM-DD"],
  "files_ready_for_upload": [
    "train.jsonl",
    "val.jsonl",
    "tokenizer_base/",
    "tokenizer_instruct/",
    "tokenizer_info_base.json",
    "tokenizer_info_instruct.json",
    "user_map.json",
    "emote_map.json"
  ],
  "estimated_upload_size_mb": 0
}
```

Print the summary to terminal and save the JSON.

---

## Notes

- All scripts standalone and runnable individually
- Use `ijson` for streaming if any JSON file exceeds 100MB
- Save intermediate results after every step
- Base model has no instruct tuning — intentional, do not add safety filtering
- `<|user:USERNAME|>` tokens are the impression learning mechanism — do not simplify
- Mistral tokenizer downloads are small (~5MB each) — full model weights are NOT needed locally
