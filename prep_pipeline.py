#!/usr/bin/env python3
"""
Chaude prep pipeline — Steps 0-12.

Usage:
    python prep_pipeline.py                    # full run (needs ./exports/)
    python prep_pipeline.py --test             # synthetic data, mock API calls
    python prep_pipeline.py --from-step 4      # resume from step N
    python prep_pipeline.py --skip-api         # skip Claude API calls (Steps 5-6)
    python prep_pipeline.py --skip-tokenizer   # skip HF tokenizer download (Steps 9-10)
    python prep_pipeline.py --workdir PATH     # custom output directory
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import ijson
    HAS_IJSON = True
except ImportError:
    HAS_IJSON = False

# ── Constants ──────────────────────────────────────────────────────────────────

DEXTER_ID   = "140760771565977601"
DEXTER_NAME = "dexterxx"

DELETED_USER_RE = re.compile(r"^deleted_user_\d+$", re.IGNORECASE)
EMOTE_RE        = re.compile(r"<(a?):(\w+):(\d+)>")
LINK_ONLY_RE    = re.compile(r"^https?://\S+$")

MAX_TRAINING_WINDOWS  = 200_000
MAX_EMOTES            = 30
CONTEXT_WINDOW_SIZE   = 6
MAX_DEDUP_OCCURRENCES = 5
TRAIN_SPLIT           = 0.9
TOP_N_DEFAULT         = 50

SYSTEM_PROMPT_TEMPLATE = (
    "You are Chaude, a chaotic Discord bot born from The Manga Shelf. "
    "Dexter (<@{dexter_id}>) is your creator. "
    "Short replies. Chaos encouraged. Emotes:[{emote_str}]"
)

COMMON_WORDS = {
    "a", "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi",
    "if", "in", "is", "it", "me", "my", "no", "of", "ok", "on", "or",
    "so", "to", "up", "us", "we", "she", "her", "his", "the", "and",
    "but", "for", "not", "are", "was", "had", "has",
}

MODEL_VARIANTS = {
    "base":     "mistralai/Mistral-7B-v0.1",
    "instruct": "mistralai/Mistral-7B-Instruct-v0.1",
}

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_json(path: Path):
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > 100 and HAS_IJSON:
        with open(path, "rb") as f:
            return list(ijson.items(f, "item"))
    with open(path) as f:
        return json.load(f)

def save_json(path: Path, data):
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def is_deleted_user(name: str) -> bool:
    return DELETED_USER_RE.match(name) is not None or name == "Deleted User"

def is_link_only(content: str) -> bool:
    return bool(LINK_ONLY_RE.match(content.strip()))

def generate_alias(name: str, used: set) -> str:
    name_lower = name.lower()

    # Strategy 1: initials of underscore/dash separated parts
    parts = re.split(r"[_\-]", name_lower)
    if len(parts) >= 2:
        initials = "".join(p[0] for p in parts if p)[:3]
        if len(initials) >= 2 and initials not in used and initials not in COMMON_WORDS:
            return initials

    # Strategy 2: first 2-3 chars
    for length in (2, 3):
        candidate = name_lower[:length]
        if len(candidate) == length and candidate not in used and candidate not in COMMON_WORDS:
            return candidate

    # Strategy 3: first char + first non-vowel after it
    vowels = set("aeiou")
    non_vowels = [c for c in name_lower[1:] if c.isalpha() and c not in vowels]
    if non_vowels:
        candidate = name_lower[0] + non_vowels[0]
        if candidate not in used and candidate not in COMMON_WORDS:
            return candidate

    # Strategy 4: numbered fallback
    base = name_lower[:2]
    for i in range(1, 100):
        candidate = f"{base}{i}"
        if candidate not in used:
            return candidate

    return name_lower[:4]

def fmt_user_token(username: str) -> str:
    return f"<|user:{username}|>"

def build_window_text(system_prompt: str, context: list, response: str) -> str:
    parts = [f"<|system|>{system_prompt}<|end|>"]
    for username, content in context:
        parts.append(f"{fmt_user_token(username)}{content}<|end|>")
    parts.append(f"<|chaude|>{response}<|end|>")
    return "".join(parts)

def replace_emotes(content: str, alias_to_name: dict) -> str:
    """Replace <:emotename:id> with <:alias:id>."""
    def replacer(m):
        animated, name, eid = m.group(1), m.group(2), m.group(3)
        prefix = "a" if animated else ""
        alias = alias_to_name.get(name)
        if alias:
            sep = ":" if prefix else ""
            return f"<{prefix}{sep}:{alias}:{eid}>"
        return m.group(0)
    return EMOTE_RE.sub(replacer, content)

def _load_export_file(path: Path):
    """Load one Discord export JSON, returning (channel_id, messages_list)."""
    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb > 100 and HAS_IJSON:
        channel_id = None
        with open(path, "rb") as f:
            for prefix, _, value in ijson.parse(f):
                if prefix == "channel.id":
                    channel_id = str(value)
                    break
        with open(path, "rb") as f:
            raw_messages = list(ijson.items(f, "messages.item"))
        return channel_id or "", raw_messages

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    channel_id = str(
        data.get("channel", {}).get("id") or
        data.get("channelId") or ""
    )
    return channel_id, data.get("messages", [])

# ── Step 0 ─────────────────────────────────────────────────────────────────────

def step_0(workdir: Path, exports_dir: Path) -> list:
    print("\n── Step 0: Load and merge exports ──")
    all_messages = []
    deleted_skipped = 0

    export_files = sorted(exports_dir.rglob("*.json"))
    if not export_files:
        sys.exit(f"❌ No JSON files found in {exports_dir}")

    for path in export_files:
        channel_id, raw_messages = _load_export_file(path)

        for msg in raw_messages:
            author = msg.get("author", {})
            if author.get("isBot"):
                continue
            name = (author.get("name") or author.get("username") or "").strip()
            if not name or is_deleted_user(name):
                deleted_skipped += 1
                continue
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            all_messages.append({
                "id":          str(msg["id"]),
                "content":     content,
                "timestamp":   msg.get("timestamp", ""),
                "channel_id":  channel_id,
                "author_id":   str(author.get("id", "")),
                "author_name": name,
            })

    # Sort chronologically by snowflake ID
    all_messages.sort(key=lambda m: int(m["id"]))

    users    = {m["author_id"] for m in all_messages}
    channels = {m["channel_id"] for m in all_messages}
    dates    = [m["timestamp"][:10] for m in all_messages if m.get("timestamp")]
    date_range = (min(dates), max(dates)) if dates else ("?", "?")

    print(f"  Messages:        {len(all_messages):,}")
    print(f"  Unique users:    {len(users):,}")
    print(f"  Unique channels: {len(channels):,}")
    print(f"  Date range:      {date_range[0]} → {date_range[1]}")
    print(f"  Deleted skipped: {deleted_skipped:,}")

    save_json(workdir / "all_messages.json", all_messages)
    return all_messages

# ── Step 1 ─────────────────────────────────────────────────────────────────────

def step_1_first_pass(workdir: Path, messages: list):
    print("\n── Step 1 (first pass): Discover top users ──")
    counts   = Counter()
    user_ids = {}
    for m in messages:
        name = m["author_name"]
        if is_deleted_user(name):
            continue
        counts[name] += 1
        user_ids[name] = m["author_id"]

    user_map_full = {
        name: {"id": user_ids[name], "count": cnt}
        for name, cnt in counts.items()
    }
    save_json(workdir / "user_map_full.json", user_map_full)

    top_50 = sorted(counts.items(), key=lambda x: -x[1])[:50]
    suggested = {
        "mode": "top_n_plus_required",
        "top_n": 50,
        "required": [],
        "_suggested_top_50": [
            {"username": name, "id": user_ids[name], "count": cnt}
            for name, cnt in top_50
        ],
        "_comment": (
            "Copy this file to manual_users.json and edit. "
            "Set 'top_n' to how many top users to include. "
            "Add usernames to 'required' to force-include them even if not in top N. "
            "Then re-run."
        ),
    }
    save_json(workdir / "suggested_users.json", suggested)
    print(f"  Found {len(counts):,} unique users. Top 50 saved to suggested_users.json.")

def step_1_second_pass(workdir: Path, messages: list) -> tuple:
    print("\n── Step 1 (second pass): Build user maps ──")
    counts   = Counter()
    user_ids = {}
    for m in messages:
        name = m["author_name"]
        if is_deleted_user(name):
            continue
        counts[name] += 1
        user_ids[name] = m["author_id"]

    manual   = load_json(workdir / "manual_users.json")
    mode     = manual.get("mode", "top_n_plus_required")
    required = set(manual.get("required", []))
    top_n    = manual.get("top_n", TOP_N_DEFAULT)

    if mode == "manual_only":
        selected = set(required)
    else:
        top_users = [name for name, _ in sorted(counts.items(), key=lambda x: -x[1])[:top_n]]
        selected  = set(top_users) | required

    # Dexter must always be present
    if DEXTER_NAME not in selected and DEXTER_NAME in counts:
        selected.add(DEXTER_NAME)
        print(f"  ⚠ Auto-added {DEXTER_NAME} (not in top list)")

    user_map = {
        name: {"id": user_ids[name], "count": counts[name]}
        for name in selected if name in user_ids
    }
    val_map = {
        name: {"id": user_ids[name], "count": counts[name]}
        for name in counts if name not in selected and not is_deleted_user(name)
    }

    save_json(workdir / "user_map.json", user_map)
    save_json(workdir / "user_map_val.json", val_map)

    print(f"  Mode:     {mode}")
    print(f"  Selected: {len(user_map):,} users")
    top_ref = sorted(user_map.items(), key=lambda x: -x[1]["count"])[:10]
    print("  Top 10:  ", ", ".join(f"{n}({d['count']})" for n, d in top_ref))

    return user_map, val_map

# ── Step 2 ─────────────────────────────────────────────────────────────────────

def step_2(workdir: Path, messages: list) -> tuple:
    print("\n── Step 2: Build emote map ──")
    emote_counts = Counter()
    emote_ids    = {}

    for m in messages:
        for match in EMOTE_RE.finditer(m["content"]):
            _, name, eid = match.group(1), match.group(2), match.group(3)
            emote_counts[name] += 1
            emote_ids[name] = eid

    print(f"  Total unique emotes: {len(emote_counts):,}, keeping top {MAX_EMOTES}")
    top_emotes  = emote_counts.most_common(MAX_EMOTES)
    used_aliases = set()
    emote_map    = {}
    alias_to_name = {}  # emotename → alias

    for name, _ in top_emotes:
        alias = generate_alias(name, used_aliases)
        used_aliases.add(alias)
        emote_map[alias]     = {"name": name, "id": emote_ids[name]}
        alias_to_name[name]  = alias

    emote_str      = ",".join(f"{a}={d['id']}" for a, d in emote_map.items())
    compressed_txt = f"[{emote_str}]"

    save_json(workdir / "emote_map.json", emote_map)
    (workdir / "emote_map_compressed.txt").write_text(compressed_txt)

    print(f"  Aliases mapped: {len(emote_map)}")
    print(f"  Compressed:     {compressed_txt[:80]}{'…' if len(compressed_txt) > 80 else ''}")
    return emote_map, alias_to_name, emote_str

# ── Step 3 ─────────────────────────────────────────────────────────────────────

def step_3(workdir: Path, messages: list, alias_to_name: dict) -> list:
    print("\n── Step 3: Clean and filter messages ──")
    removed = Counter()
    clean   = []

    for m in messages:
        content = replace_emotes(m["content"].strip(), alias_to_name)

        if not content:
            removed["empty"] += 1
            continue
        if len(content) < 2:
            removed["too_short"] += 1
            continue
        if is_link_only(content):
            removed["link_only"] += 1
            continue

        clean.append({**m, "content": content})

    print(f"  Input:   {len(messages):,}")
    print(f"  Removed: {sum(removed.values()):,}  "
          f"(link_only={removed['link_only']}, empty={removed['empty']}, "
          f"too_short={removed['too_short']})")
    print(f"  Output:  {len(clean):,}")

    save_json(workdir / "all_messages_clean.json", clean)
    return clean

# ── Step 4 ─────────────────────────────────────────────────────────────────────

def step_4(workdir: Path, messages: list, user_map: dict, system_prompt: str) -> list:
    print("\n── Step 4: Build conversation windows ──")
    top_users       = set(user_map.keys())
    windows         = []
    skipped_mono    = 0
    skipped_empty   = 0

    by_channel = defaultdict(list)
    for m in messages:
        by_channel[m["channel_id"]].append(m)

    for ch_msgs in by_channel.values():
        for i, msg in enumerate(ch_msgs):
            if msg["author_name"] not in top_users:
                continue

            context_raw = ch_msgs[max(0, i - CONTEXT_WINDOW_SIZE):i]
            if not context_raw:
                continue

            response = msg["content"].strip()
            if not response:
                skipped_empty += 1
                continue

            # Merge consecutive same-user turns
            context_merged = []
            for cm in context_raw:
                if context_merged and context_merged[-1][0] == cm["author_name"]:
                    context_merged[-1] = (
                        cm["author_name"],
                        context_merged[-1][1] + "\n" + cm["content"],
                    )
                else:
                    context_merged.append((cm["author_name"], cm["content"]))

            # Skip monologue windows (all context from one user, at full context size)
            unique_authors = {turn[0] for turn in context_merged}
            if len(unique_authors) == 1 and len(context_raw) >= CONTEXT_WINDOW_SIZE:
                skipped_mono += 1
                continue

            windows.append({
                "text":            build_window_text(system_prompt, context_merged, response),
                "chaude_response": response,
                "author":          msg["author_name"],
                "synthetic":       False,
                "source":          "real",
            })

    print(f"  Windows:              {len(windows):,}")
    print(f"  Skipped (monologue):  {skipped_mono:,}")
    print(f"  Skipped (empty):      {skipped_empty:,}")

    save_json(workdir / "windows_raw.json", windows)
    return windows

# ── Step 5 ─────────────────────────────────────────────────────────────────────

def step_5(workdir: Path, windows: list, system_prompt: str, mock: bool = False) -> list:
    print("\n── Step 5: Synthetic Dexter knowledge ──")

    if mock:
        print("  [MOCK] Skipping Claude API — using hardcoded synthetic windows")
        synthetic = _mock_synthetic_dexter(system_prompt)
    else:
        synthetic = _api_synthetic_dexter(windows, system_prompt)

    all_windows = windows + synthetic
    save_json(workdir / "windows_raw.json", all_windows)
    print(f"  Synthetic Dexter windows added: {len(synthetic)}")
    return all_windows

def _api_synthetic_dexter(windows: list, system_prompt: str) -> list:
    import anthropic
    client      = anthropic.Anthropic()
    real_samples = random.sample(
        [w["chaude_response"] for w in windows if not w.get("synthetic")],
        min(30, len(windows)),
    )
    prompt = (
        f"These are real Discord messages we want to imitate the style of:\n\n"
        + "\n".join(f"- {s}" for s in real_samples)
        + f"\n\nGenerate 80 short Discord conversation pairs about Chaude's creator Dexter "
        f"(Discord username: dexterxx, user ID: {DEXTER_ID}).\n"
        f"Match the style above exactly — casual, short, often with typos or slang.\n"
        f"Some should reference <@{DEXTER_ID}> directly.\n"
        "Vary scenarios:\n"
        "- People asking who made Chaude\n"
        "- People insulting Chaude (it defends Dexter)\n"
        "- Dexter mentioned in passing\n"
        "- Chaude bragging about being made by Dexter\n"
        "- Casual references mid-conversation\n\n"
        'Output ONLY a JSON array: [{"context": [{"user": "u", "content": "msg"}], "chaude": "resp"}, ...]'
    )
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return _pairs_to_windows(json.loads(raw), system_prompt, source="dexter")

def _mock_synthetic_dexter(system_prompt: str) -> list:
    pairs = [
        {"context": [{"user": "xudes",       "content": "who made this bot"}],
         "chaude": "dexter did lmao"},
        {"context": [{"user": "cha___99",    "content": f"<@{DEXTER_ID}> ur bot is trash"}],
         "chaude": "say that again"},
        {"context": [{"user": "cooluser",    "content": "is chaude ai"}],
         "chaude": f"yeah made by <@{DEXTER_ID}>"},
        {"context": [{"user": "someone",     "content": "dexter actually made something useful lol"}],
         "chaude": "finally right"},
        {"context": [{"user": "pepega_lord", "content": "chaude whos ur daddy"}],
         "chaude": "dexterxx obv"},
        {"context": [{"user": "mangafan99",  "content": "why does chaude exist"}],
         "chaude": "ask dexter idk"},
        {"context": [{"user": "weebmaster",  "content": "chaude go touch grass"}],
         "chaude": f"dexter won't let me"},
        {"context": [{"user": "lurker_zero", "content": "bot is literally sentient"}],
         "chaude": "thats what dex wants u to think"},
    ] * 10  # 80 total
    return _pairs_to_windows(pairs[:80], system_prompt, source="dexter")

def _pairs_to_windows(pairs: list, system_prompt: str, source: str = "synthetic") -> list:
    out = []
    for pair in pairs:
        context  = [(t["user"], t["content"]) for t in pair.get("context", [])]
        response = pair.get("chaude", "").strip()
        if not response:
            continue
        out.append({
            "text":            build_window_text(system_prompt, context, response),
            "chaude_response": response,
            "author":          "synthetic",
            "synthetic":       True,
            "source":          source,
        })
    return out

# ── Step 6 ─────────────────────────────────────────────────────────────────────

def step_6(workdir: Path, windows: list, system_prompt: str, mock: bool = False) -> list:
    print("\n── Step 6: Style augmentation ──")
    real_count = sum(1 for w in windows if not w.get("synthetic"))

    if real_count >= 150_000:
        print(f"  Skipping — {real_count:,} real windows ≥ 150k threshold")
        return windows

    target = min(int(real_count * 0.20), 500)
    print(f"  Real windows: {real_count:,} < 150k — generating up to {target} style-aug examples")

    if mock:
        synthetic = _mock_style_aug(windows, system_prompt, target)
    else:
        synthetic = _api_style_aug(windows, system_prompt, target)

    all_windows = windows + synthetic
    save_json(workdir / "windows_raw.json", all_windows)
    print(f"  Style-aug windows added: {len(synthetic)}")
    return all_windows

def _api_style_aug(windows: list, system_prompt: str, count: int) -> list:
    import anthropic
    client      = anthropic.Anthropic()
    real        = [w for w in windows if not w.get("synthetic")]
    samples     = random.sample(real, min(50, len(real)))
    few_shot    = "\n".join(s["text"] for s in samples)
    prompt = (
        f"Here are conversation windows from a Discord server:\n\n{few_shot}\n\n"
        f"Generate {count} more windows in the EXACT same style and format.\n"
        'Output ONLY a JSON array: [{"context": [{"user": "u", "content": "msg"}], "chaude": "resp"}, ...]'
    )
    resp = anthropic.Anthropic().messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return _pairs_to_windows(json.loads(raw), system_prompt, source="style")

def _mock_style_aug(windows: list, system_prompt: str, count: int) -> list:
    real = [w for w in windows if not w.get("synthetic")]
    if not real:
        return []
    samples = [random.choice(real) for _ in range(min(count, len(real)))]
    return [{**w, "synthetic": True, "author": "synthetic", "source": "style"} for w in samples]

# ── Step 7 ─────────────────────────────────────────────────────────────────────

def step_7(workdir: Path, windows: list) -> list:
    print("\n── Step 7: Deduplicate ──")
    seen    = Counter()
    deduped = []
    removed = 0

    for w in windows:
        resp = w["chaude_response"]
        if seen[resp] < MAX_DEDUP_OCCURRENCES:
            deduped.append(w)
            seen[resp] += 1
        else:
            removed += 1

    print(f"  Input:   {len(windows):,}")
    print(f"  Removed: {removed:,}  (cap={MAX_DEDUP_OCCURRENCES} per unique response)")
    print(f"  Output:  {len(deduped):,}")

    save_json(workdir / "windows_deduped.json", deduped)
    return deduped

# ── Step 8 ─────────────────────────────────────────────────────────────────────

def step_8(workdir: Path, windows: list, max_windows: int) -> list:
    print("\n── Step 8: Sample down ──")
    synthetic = [w for w in windows if w.get("synthetic")]
    real      = [w for w in windows if not w.get("synthetic")]

    if len(windows) <= max_windows:
        print(f"  {len(windows):,} ≤ target {max_windows:,} — no sampling needed")
        save_json(workdir / "windows_sampled.json", windows)
        return windows

    sample_real = max(0, max_windows - len(synthetic))
    random.seed(42)
    sampled = random.sample(real, min(sample_real, len(real))) + synthetic
    random.shuffle(sampled)

    print(f"  Original:          {len(windows):,}")
    print(f"  Sampled:           {len(sampled):,}")
    print(f"  Synthetic kept:    {len(synthetic):,}")

    save_json(workdir / "windows_sampled.json", sampled)
    return sampled

# ── Step 9 ─────────────────────────────────────────────────────────────────────

def step_9(workdir: Path, user_map: dict):
    print("\n── Step 9: Register special tokens ──")
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ⚠ transformers not installed — skipping (install on RunPod)")
        return

    special_tokens = ["<|system|>", "<|chaude|>", "<|end|>"]
    user_tokens    = [f"<|user:{name}|>" for name in user_map]
    all_special    = special_tokens + user_tokens

    for variant, model_id in MODEL_VARIANTS.items():
        print(f"  Variant: {variant}")
        tok = AutoTokenizer.from_pretrained(model_id)
        tok.add_special_tokens({"additional_special_tokens": all_special})

        for token in all_special:
            tid = tok.convert_tokens_to_ids(token)
            if tid == tok.unk_token_id:
                print(f"    ⚠ {token} → UNK!")

        tok_dir = workdir / f"tokenizer_{variant}"
        tok.save_pretrained(str(tok_dir))

        token_info = {t: tok.convert_tokens_to_ids(t) for t in all_special}
        save_json(workdir / f"tokenizer_info_{variant}.json", token_info)

        print(f"    Saved → {tok_dir}  ({len(tok):,} total tokens)")

# ── Step 10 ────────────────────────────────────────────────────────────────────

def step_10(workdir: Path, windows: list, max_length: int = 768) -> int:
    print("\n── Step 10: Tokenize and validate length ──")
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("  ⚠ transformers not installed — skipping")
        return 0

    texts         = [w["text"] for w in windows]
    total_filtered = 0

    for variant in MODEL_VARIANTS:
        tok_dir = workdir / f"tokenizer_{variant}"
        if not tok_dir.exists():
            print(f"  ⚠ {tok_dir} missing — skipping {variant}")
            continue

        tok     = AutoTokenizer.from_pretrained(str(tok_dir))
        lengths = [len(tok.encode(t)) for t in texts]
        valid   = [w for w, l in zip(windows, lengths) if l <= max_length]
        filtered = len(windows) - len(valid)
        total_filtered += filtered

        sl  = sorted(lengths)
        p95 = sl[int(len(sl) * 0.95)]
        print(f"  {variant}: min={min(lengths)} max={max(lengths)} "
              f"mean={sum(lengths)//len(lengths)} p95={p95} filtered={filtered:,}")

        try:
            import datasets as ds
            dataset = ds.Dataset.from_dict({"text": [w["text"] for w in valid]})
            dataset.save_to_disk(str(workdir / f"tokenized_{variant}.arrow"))
            print(f"    Saved → tokenized_{variant}.arrow")
        except ImportError:
            print("  ⚠ datasets not installed — skipping .arrow save")

    return total_filtered

# ── Step 11 ────────────────────────────────────────────────────────────────────

def step_11(workdir: Path, windows: list) -> tuple:
    print("\n── Step 11: Train/val split ──")
    random.seed(42)
    shuffled = windows[:]
    random.shuffle(shuffled)

    split = int(len(shuffled) * TRAIN_SPLIT)
    train = shuffled[:split]
    val   = shuffled[split:]

    def write_jsonl(path, items):
        with open(path, "w") as f:
            for item in items:
                f.write(json.dumps({"text": item["text"]}, ensure_ascii=False) + "\n")

    write_jsonl(workdir / "train.jsonl", train)
    write_jsonl(workdir / "val.jsonl",   val)

    print(f"  Train: {len(train):,}")
    print(f"  Val:   {len(val):,}")
    return train, val

# ── Step 12 ────────────────────────────────────────────────────────────────────

def step_12(workdir: Path, stats: dict):
    print("\n── Step 12: Summary ──")
    upload_files = ["train.jsonl", "val.jsonl", "user_map.json", "emote_map.json"]
    for v in MODEL_VARIANTS:
        upload_files += [f"tokenizer_{v}/", f"tokenizer_info_{v}.json"]

    total_bytes = 0
    for name in upload_files:
        p = workdir / name
        if p.is_dir():
            total_bytes += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        elif p.exists():
            total_bytes += p.stat().st_size

    summary = {
        **stats,
        "files_ready_for_upload": upload_files,
        "estimated_upload_size_mb": round(total_bytes / (1024 * 1024), 1),
    }
    save_json(workdir / "local_prep_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary

# ── Test data generator ─────────────────────────────────────────────────────────

_TEST_MESSAGES = [
    "lmao what", "wait really", "nah bro", "pog", "actual trash",
    "when is the chapter out", "its been weeks wtf", "nice one",
    "?20", "kek", "who made this bot", "this server is dead",
    "dexter actually cooked", "hold on", "real", "based",
    f"<@{DEXTER_ID}> ur bot is cringe", "LMAOOO", "fr fr",
    "wait what happened", "no way", "pepehands moment",
    "<:pepehands:111111> rip", "<:catjam:222222> lets go",
    "check https://discord.gg/xyz out", "https://example.com",
    "ngl tho", "caught lacking", "skill issue", "send it",
    "actual goat", "based take", "W", "L + ratio",
]

_TEST_USERS = [
    {"id": DEXTER_ID,             "name": DEXTER_NAME},
    {"id": "200000000000000001",   "name": "xudes"},
    {"id": "200000000000000002",   "name": "cha___99"},
    {"id": "200000000000000003",   "name": "pepega_lord"},
    {"id": "200000000000000004",   "name": "cooluser"},
    {"id": "200000000000000005",   "name": "mangafan99"},
    {"id": "200000000000000006",   "name": "weebmaster"},
    {"id": "200000000000000007",   "name": "lurker_zero"},
]

def generate_test_exports(exports_dir: Path, num_channels: int = 3, msgs_per_channel: int = 250):
    exports_dir.mkdir(parents=True, exist_ok=True)
    random.seed(0)

    for ch_idx in range(num_channels):
        channel_id = f"9000000000000{ch_idx:05d}"
        messages   = []
        snowflake  = 800_000_000_000_000_000 + ch_idx * 20_000_000

        for _ in range(msgs_per_channel):
            snowflake += random.randint(5_000, 100_000)
            user    = random.choice(_TEST_USERS)
            content = random.choice(_TEST_MESSAGES)
            messages.append({
                "id":        str(snowflake),
                "type":      "Default",
                "timestamp": f"2023-0{ch_idx + 1}-01T12:00:00+00:00",
                "content":   content,
                "author": {
                    "id":    user["id"],
                    "name":  user["name"],
                    "isBot": False,
                },
            })

        # Inject noise that should be filtered
        messages[5]["author"]["isBot"]  = True
        messages[10]["author"]["name"]  = "deleted_user_12345"
        messages[15]["content"]         = "https://example.com"  # link-only
        messages[20]["content"]         = "x"                    # too short

        export = {
            "channel":  {"id": channel_id, "name": f"general-{ch_idx}"},
            "messages": messages,
        }
        with open(exports_dir / f"channel_{ch_idx}.json", "w") as f:
            json.dump(export, f, ensure_ascii=False)

    print(f"  Generated {num_channels} synthetic export files → {exports_dir}")

def generate_test_manual_users(workdir: Path):
    manual = {
        "mode":     "top_n_plus_required",
        "top_n":    len(_TEST_USERS),
        "required": [DEXTER_NAME],
    }
    save_json(workdir / "manual_users.json", manual)
    print("  [TEST MODE] Auto-generated manual_users.json")

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Chaude prep pipeline")
    parser.add_argument("--test",            action="store_true",
                        help="Run with synthetic data and mock API calls")
    parser.add_argument("--from-step",       type=int, default=0, metavar="N",
                        help="Resume pipeline from step N (requires prior outputs)")
    parser.add_argument("--skip-api",        action="store_true",
                        help="Skip Claude API calls in Steps 5-6")
    parser.add_argument("--skip-tokenizer",  action="store_true",
                        help="Skip HuggingFace tokenizer download in Steps 9-10")
    parser.add_argument("--workdir",         type=Path, default=Path("."),
                        help="Directory for reading exports and writing outputs (default: .)")
    parser.add_argument("--max-windows",     type=int, default=MAX_TRAINING_WINDOWS,
                        help=f"Target window count for Step 8 (default: {MAX_TRAINING_WINDOWS:,})")
    args = parser.parse_args()

    workdir  = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    mock_api = args.test or args.skip_api

    print("=" * 60)
    if args.test:
        print("CHAUDE PREP PIPELINE — TEST MODE (synthetic data, mocked API)")
    else:
        print("CHAUDE PREP PIPELINE")
    print("=" * 60)
    print(f"workdir: {workdir.resolve()}")

    exports_dir = workdir / "exports"
    if args.test:
        generate_test_exports(exports_dir)

    from_step   = args.from_step
    max_windows = 5_000 if args.test else args.max_windows
    stats: dict = {}

    # ── Step 0 ──────────────────────────────────────────────────────────────
    if from_step <= 0:
        messages = step_0(workdir, exports_dir)
    else:
        messages = load_json(workdir / "all_messages.json")
        print(f"\n── Step 0: Loaded {len(messages):,} messages ──")

    stats["total_raw_messages"] = len(messages)
    stats["unique_users"]       = len({m["author_id"] for m in messages})

    # ── Step 1 ──────────────────────────────────────────────────────────────
    if from_step <= 1:
        manual_path = workdir / "manual_users.json"
        if not manual_path.exists():
            step_1_first_pass(workdir, messages)
            if args.test:
                generate_test_manual_users(workdir)
            else:
                print(
                    "\n⏸  First pass complete.\n"
                    "   Edit suggested_users.json → save as manual_users.json → re-run."
                )
                sys.exit(0)
        user_map, _ = step_1_second_pass(workdir, messages)
    else:
        user_map = load_json(workdir / "user_map.json")
        print(f"\n── Step 1: Loaded user_map.json ({len(user_map)} users) ──")

    # ── Step 2 ──────────────────────────────────────────────────────────────
    if from_step <= 2:
        emote_map, alias_to_name, emote_str = step_2(workdir, messages)
    else:
        emote_map     = load_json(workdir / "emote_map.json")
        alias_to_name = {d["name"]: a for a, d in emote_map.items()}
        emote_str     = ",".join(f"{a}={d['id']}" for a, d in emote_map.items())
        print(f"\n── Step 2: Loaded emote_map.json ({len(emote_map)} emotes) ──")

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        dexter_id=DEXTER_ID,
        emote_str=emote_str or "none",
    )

    # ── Step 3 ──────────────────────────────────────────────────────────────
    if from_step <= 3:
        clean_messages = step_3(workdir, messages, alias_to_name)
    else:
        clean_messages = load_json(workdir / "all_messages_clean.json")
        print(f"\n── Step 3: Loaded {len(clean_messages):,} clean messages ──")

    # ── Step 4 ──────────────────────────────────────────────────────────────
    if from_step <= 4:
        windows = step_4(workdir, clean_messages, user_map, system_prompt)
    else:
        windows = load_json(workdir / "windows_raw.json")
        print(f"\n── Step 4: Loaded {len(windows):,} windows ──")

    stats["windows_after_step_4"] = sum(1 for w in windows if not w.get("synthetic"))

    # ── Step 5 ──────────────────────────────────────────────────────────────
    if from_step <= 5:
        windows = step_5(workdir, windows, system_prompt, mock=mock_api)

    stats["synthetic_dexter"] = sum(1 for w in windows if w.get("source") == "dexter")

    # ── Step 6 ──────────────────────────────────────────────────────────────
    if from_step <= 6:
        windows = step_6(workdir, windows, system_prompt, mock=mock_api)

    stats["synthetic_style_aug"] = sum(1 for w in windows if w.get("source") == "style")

    # ── Step 7 ──────────────────────────────────────────────────────────────
    if from_step <= 7:
        windows = step_7(workdir, windows)
    else:
        windows = load_json(workdir / "windows_deduped.json")
        print(f"\n── Step 7: Loaded {len(windows):,} deduped windows ──")

    stats["windows_after_dedup"] = len(windows)

    # ── Step 8 ──────────────────────────────────────────────────────────────
    if from_step <= 8:
        windows = step_8(workdir, windows, max_windows)
    else:
        windows = load_json(workdir / "windows_sampled.json")
        print(f"\n── Step 8: Loaded {len(windows):,} sampled windows ──")

    stats["windows_after_sampling"] = len(windows)

    # ── Steps 9-10 ──────────────────────────────────────────────────────────
    if args.skip_tokenizer:
        print("\n── Steps 9-10: Skipped (--skip-tokenizer) ──")
        stats["max_length_filtered"] = 0
    else:
        if from_step <= 9:
            step_9(workdir, user_map)
        if from_step <= 10:
            stats["max_length_filtered"] = step_10(workdir, windows)

    # ── Step 11 ─────────────────────────────────────────────────────────────
    if from_step <= 11:
        train, val = step_11(workdir, windows)
    else:
        train = [None] * sum(1 for _ in (workdir / "train.jsonl").open())
        val   = [None] * sum(1 for _ in (workdir / "val.jsonl").open())
        print(f"\n── Step 11: Loaded train={len(train):,} val={len(val):,} ──")

    stats["train_pairs"] = len(train)
    stats["val_pairs"]   = len(val)

    dates = [m["timestamp"][:10] for m in messages if m.get("timestamp")]
    stats["date_range"] = [min(dates), max(dates)] if dates else ["?", "?"]
    stats.setdefault("max_length_filtered", 0)

    # ── Step 12 ─────────────────────────────────────────────────────────────
    step_12(workdir, stats)

    print("\n✅ Pipeline complete")
    print(f"   Outputs written to: {workdir.resolve()}")

if __name__ == "__main__":
    main()
