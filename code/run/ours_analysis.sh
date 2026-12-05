#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for MODEL in gemma2b qwen3_4b; do
  python -m csv_rag.run lambda --model "$MODEL"
done
python -m csv_rag.ablation --models qwen3_4b gemma9b
python -m csv_rag.figures separability --models gemma2b qwen3_4b --pca-model qwen3_4b
python -m csv_rag.figures studies --models gemma2b qwen3_4b
