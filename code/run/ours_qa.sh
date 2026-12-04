#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$1
BATCH_SIZE=${BATCH_SIZE:-32}
for DATASET in nq triviaqa; do
  for SEED in ${SEEDS:-42}; do
    python -m csv_rag.score --model "$MODEL" --seed "$SEED" --batch-size "$BATCH_SIZE" \
      --input ../data/top10/test_retrieval_top10_${DATASET}.json \
      --output results/qa/scores/${MODEL}_${DATASET}_seed${SEED}.json
  done
done
python qa/manifest.py --model "$MODEL" --output results/qa/manifests/${MODEL}.json
python qa/manifest.py --model "$MODEL" --seeds 42 --thresholds 0.3 0.7 --output results/qa/manifests/${MODEL}_tau.json
python qa/generate.py --model "$MODEL" --manifest results/qa/manifests/${MODEL}.json
python qa/generate.py --model "$MODEL" --manifest results/qa/manifests/${MODEL}_tau.json
python qa/evaluate.py
