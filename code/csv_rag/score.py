import argparse
from pathlib import Path

import numpy as np

from .common import CONFIG, MODELS, load_json, run_dir, save_json
from .data import build_prompt
from .model import load_scorer
from .train import predict


def load_pool(path):
    obj = load_json(path)
    if isinstance(obj, dict) and "data" in obj:
        return obj.get("meta", {}) if isinstance(obj.get("meta"), dict) else {}, obj["data"]
    return {}, obj


def row_docs(row):
    docs = row.get("retrieved_docs") or []
    if not docs and row.get("retrieved_doc") is not None:
        docs = [row["retrieved_doc"]]
    return docs


def score_pool(model, seed, pool_path, output, batch_size, checkpoint=None):
    checkpoint = checkpoint or run_dir("natural", model) / "seeds" / f"seed{seed}.pt"
    lm, tokenizer, ckpt = load_scorer(model, checkpoint)
    meta, rows = load_pool(pool_path)
    flat = [(q, rank, doc) for q, row in enumerate(rows) for rank, doc in enumerate(row_docs(row))]
    prompts = [tokenizer(build_prompt(rows[q]["question"], doc), return_tensors="pt").input_ids for q, _, doc in flat]
    scores, _ = predict(lm, prompts, ckpt["prototypes"], int(ckpt["cls_layer"]), float(ckpt["temperature"]),
                        tokenizer.pad_token_id, batch_size)
    cursor, data = 0, []
    for row in rows:
        scored = []
        for rank, doc in enumerate(row_docs(row)):
            scored.append({"rank": rank, "score": float(scores[cursor]), "doc": doc, "detail": {}})
            cursor += 1
        data.append({**row, "scored_docs": scored})
    values = np.asarray(scores, dtype=float)
    save_json({"meta": {"input": str(pool_path), "dataset": meta.get("dataset"), "selector": f"csv_{model}_seed{seed}",
                        "num_questions": len(rows), "num_docs": len(flat), "score_mean": float(values.mean()),
                        "checkpoint": str(checkpoint), "inject_layer": int(ckpt["inject_layer"]),
                        "cls_layer": int(ckpt["cls_layer"])},
               "data": data}, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    if args.output.exists():
        print(f"[skip] {args.output}")
        return
    score_pool(args.model, args.seed, args.input, args.output, args.batch_size, args.checkpoint)


if __name__ == "__main__":
    main()
