from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from experiment_common import extract_doc_text

DEFAULT_MODEL = "naver/provence-reranker-debertav3-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def load_rows(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload.get("meta", {}), payload["data"]
    if isinstance(payload, list):
        return {}, payload
    raise ValueError(f"Unsupported Top-10 input: {path}")


def pruned_doc(original: Any, text: str) -> dict[str, Any]:
    if isinstance(original, dict):
        output = dict(original)
    else:
        output = {}
    output["text"] = text
    output.pop("title", None)
    return output


def main() -> None:
    args = parse_args()
    source_meta, rows = load_rows(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No input rows")

    print(
        f"[provence] input={args.input} n={len(rows)} topk={args.topk} "
        f"threshold={args.threshold} model={args.model}"
    )
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to("cuda").eval()

    output_rows = []
    total_available = 0
    total_kept = 0
    fallback_count = 0
    start = time.time()

    for start_idx in range(0, len(rows), args.chunk):
        chunk = rows[start_idx : start_idx + args.chunk]
        chunk_docs = [
            (row.get("retrieved_docs") or [])[: args.topk]
            for row in chunk
        ]
        if any(not docs for docs in chunk_docs):
            raise ValueError(f"Missing retrieved_docs near row {start_idx}")
        queries = [row["question"] for row in chunk]
        contexts = [
            [extract_doc_text(doc) for doc in docs]
            for docs in chunk_docs
        ]
        result = model.process(
            queries,
            contexts,
            threshold=args.threshold,
            always_select_title=True,
            enable_warnings=False,
            reorder=False,
        )
        pruned_contexts = result["pruned_context"]

        for local_idx, (row, docs, pruned) in enumerate(
            zip(chunk, chunk_docs, pruned_contexts)
        ):
            selected = []
            for rank, (doc, text) in enumerate(zip(docs, pruned)):
                text = (text or "").strip()
                if not text:
                    continue
                selected.append({
                    "rank": rank,
                    "score": 1.0,
                    "doc": pruned_doc(doc, text),
                    "detail": {
                        "selector": "provence",
                        "threshold": float(args.threshold),
                        "original_rank": rank,
                    },
                })
            if not selected:
                fallback_count += 1
                selected = [{
                    "rank": 0,
                    "score": 1.0,
                    "doc": docs[0],
                    "detail": {
                        "selector": "provence",
                        "threshold": float(args.threshold),
                        "fallback": "original_top1",
                        "original_rank": 0,
                    },
                }]

            total_available += len(docs)
            total_kept += len(selected)
            output_rows.append({
                "idx": row.get("idx", start_idx + local_idx),
                "source_dataset": row.get(
                    "source_dataset", source_meta.get("dataset")
                ),
                "question": row["question"],
                "answers": row.get("answers", []),
                "retrieved_doc": selected[0]["doc"],
                "retrieved_docs": [item["doc"] for item in selected],
                "scored_docs": selected,
                "provence": {
                    "threshold": float(args.threshold),
                    "num_available_docs": len(docs),
                    "num_kept_docs": len(selected),
                    "fallback_top1": bool(
                        selected[0]["detail"].get("fallback")
                    ),
                },
            })
        done = min(start_idx + args.chunk, len(rows))
        print(
            f"[provence] {done}/{len(rows)} "
            f"avg_kept={total_kept / done:.3f}",
            flush=True,
        )

    elapsed = time.time() - start
    payload = {
        "meta": {
            "dataset": source_meta.get("dataset"),
            "selector": "provence",
            "model": args.model,
            "threshold": float(args.threshold),
            "topk": int(args.topk),
            "num_samples": len(output_rows),
            "total_available_docs": total_available,
            "total_kept_docs": total_kept,
            "avg_kept_docs": total_kept / len(output_rows),
            "fallback_top1_count": fallback_count,
            "elapsed_sec": elapsed,
            "input_file": str(args.input),
            "official_api": "AutoModel.process",
            "always_select_title": True,
            "reorder": False,
        },
        "data": output_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[saved] {args.output}; avg_kept={payload['meta']['avg_kept_docs']:.3f}; "
        f"fallback={fallback_count}; elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
