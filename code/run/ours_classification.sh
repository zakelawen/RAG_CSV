#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1
shift
for SETTING in natural controlled; do
  python -m csv_rag.run search --model "$MODEL" --setting "$SETTING" "$@"
  python -m csv_rag.run seeds --model "$MODEL" --setting "$SETTING" "$@"
done
python -m csv_rag.run report
