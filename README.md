# Relevance Is Not Evidence

Code and data for *Relevance Is Not Evidence: Separating Answer-Supporting Passages in Frozen LLM Hidden States for
Reliable RAG* (AAAI 2027).

![Overview of CSV-guided prototype classification](assets/framework.png)

Retrievers rank passages by relevance, but a relevant passage does not always support the answer. Building on the
Truthfulness Separator Vector (TSV) of [Park et al. (2025)](https://github.com/deeplearning-wisc/tsv), we keep the target
LLM frozen, inject a single trainable **Context Separator Vector (CSV)** into one Transformer layer, and score each
question–passage pair with a **prototype classifier** on the resulting hidden states. At inference, only passages whose
answer-support score passes a threshold are given to the LLM, with no external model or reference answer.

We also build a passage-level answer-support benchmark from Natural Questions and TriviaQA with two settings:
*controlled* (gold passage vs. relevant non-supporting passage) and *natural* (top-ranked DPR passages).

## Layout

- `data/`: the benchmark (`controlled/` and `natural/`)
- `code/csv_rag/`: our method
- `code/scripts/`: baselines and benchmark construction
- `code/config/experiments.json`: all settings

## Setup

```bash
conda create -n csv_rag python=3.12 -y
conda activate csv_rag
pip install -r code/requirements.txt
```

Models are downloaded from the Hugging Face Hub (Gemma 2 requires accepting its license). To use local copies, set
`GEMMA_MODEL_PATH`, `QWEN3_4B_MODEL_PATH` and `GEMMA9B_MODEL_PATH`.

## Running our method

From `code/`:

```bash
bash run/ours_classification.sh gemma2b
bash run/ours_classification.sh qwen3_4b
bash run/ours_classification.sh gemma9b --checkpointing
```

This selects the layers and the training epoch on a held-out 10% validation split, trains the selected configuration
and evaluates it on both settings. Results are written to `results/csv/summary.md`.

For downstream QA, build the Top-10 DPR pools with `python scripts/prepare_top10_retrieval.py`, then run

```bash
bash run/ours_qa.sh gemma2b
```

EM and F1 are written to `results/qa/summary.json`.

## Acknowledgements

The separator vector and the EMA prototype classifier follow TSV (Park et al., *Steer LLM Latents for Hallucination
Detection*, ICML 2025). Parts of `code/csv_rag/model.py` and `code/csv_rag/train.py` are adapted from the
[TSV code](https://github.com/deeplearning-wisc/tsv), released under the Apache License 2.0 (copy in
`code/csv_rag/LICENSE_TSV`). The SePer baseline in `code/third_party/seper` keeps its original license.
