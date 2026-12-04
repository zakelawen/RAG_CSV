from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))

from step2_retrieve import DPRRetriever, load_wiki_dpr
from step5_prepare_test import TEST_QA_FILES, load_test_queries

DATASETS = ("nq", "triviaqa")


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="nq,triviaqa", help="Comma-separated subset of nq,triviaqa")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="Debug: first N questions per dataset")
    p.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT.parent / "data" / "top10")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize_datasets(text: str) -> list[str]:
    out = []
    aliases = {"tqa": "triviaqa", "trivia": "triviaqa", "naturalquestions": "nq"}
    for part in text.split(","):
        ds = aliases.get(part.strip().lower(), part.strip().lower())
        if not ds:
            continue
        if ds not in DATASETS:
            raise ValueError(f"Unknown dataset: {ds}")
        out.append(ds)
    return out


def main() -> None:
    args = parse_args()
    datasets = normalize_datasets(args.datasets)
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    ds = load_wiki_dpr()
    retriever = DPRRetriever(ds)

    for dataset in datasets:
        qa_path = TEST_QA_FILES[dataset]
        out_path = args.output_dir / f"test_retrieval_top{args.top_k}_{dataset}.json"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path} exists; pass --overwrite to rebuild")
            continue

        queries = load_test_queries(qa_path)
        if args.limit is not None:
            queries = queries[: args.limit]
        print(f"[retrieve] dataset={dataset} n={len(queries)} top_k={args.top_k}")

        rows = []
        for idx, item in enumerate(tqdm(queries, desc=f"{dataset} top-{args.top_k}")):
            docs = retriever.retrieve(item["question"], top_k=args.top_k)
            rows.append(
                {
                    "idx": idx,
                    "source_dataset": dataset,
                    "question": item["question"],
                    "answers": item.get("answers", []),
                    "retrieved_docs": docs,
                    "retrieved_doc": docs[0] if docs else None,
                }
            )

        payload = {
            "meta": {
                "dataset": dataset,
                "top_k": args.top_k,
                "num_samples": len(rows),
                "source_qa_file": str(qa_path),
                "retriever": "facebook/dpr-question_encoder-single-nq-base + local wiki_dpr_nq FAISS",
            },
            "data": rows,
        }
        dump_json(out_path, payload)
        print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
