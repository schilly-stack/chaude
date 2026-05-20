#!/bin/bash
set -e

# Clone and build llama.cpp if not present
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp
    cd llama.cpp
    make LLAMA_CUDA=1 -j$(nproc)
    cd ..
fi

# Notify via webhook if available
notify() {
    if [ -n "$DISCORD_WEBHOOK_URL" ]; then
        curl -s -X POST "$DISCORD_WEBHOOK_URL" \
            -H "Content-Type: application/json" \
            -d "{\"content\": \"$1\"}" > /dev/null || true
    fi
    echo "$1"
}

for variant in base instruct; do
    merged_dir="./merged_${variant}"

    if [ ! -d "$merged_dir" ]; then
        notify "⚠️ ${variant}: merged model not found at ${merged_dir} — skipping"
        continue
    fi

    notify "🔄 Converting ${variant} to GGUF"

    python llama.cpp/convert_hf_to_gguf.py "./${merged_dir}" \
        --outfile "chaude_${variant}_f16.gguf"

    notify "📦 Quantizing ${variant} → Q4_K_M"
    ./llama.cpp/llama-quantize "chaude_${variant}_f16.gguf" \
        "chaude_${variant}_q4km.gguf" Q4_K_M

    notify "📦 Quantizing ${variant} → Q3_K_M"
    ./llama.cpp/llama-quantize "chaude_${variant}_f16.gguf" \
        "chaude_${variant}_q3km.gguf" Q3_K_M

    notify "✅ ${variant} GGUF done"
done

notify "🎉 GGUF conversion complete"
