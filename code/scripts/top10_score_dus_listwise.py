from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PROJECT_ROOT
sys.path.insert(0, str(ARTIFACT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))

from dus_utilityqwen_baseline import (
    DEFAULT_SELECTOR,
    DEFAULT_SELECTOR_SUBFOLDER,
    apply_chat_template,
    load_selector,
    post,
    prefix,
    truncate_words,
)
from experiment_common import extract_doc_text


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--selector-path", default=DEFAULT_SELECTOR)
    p.add_argument("--selector-subfolder", default=DEFAULT_SELECTOR_SUBFOLDER)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-doc-words", type=int, default=120)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_rows(path: Path, limit: int | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    obj = load_json(path)
    if isinstance(obj, dict) and "data" in obj:
        meta = obj.get("meta", {}) if isinstance(obj.get("meta"), dict) else {}
        rows = obj["data"]
    elif isinstance(obj, list):
        meta = {}
        rows = obj
    else:
        raise ValueError(f"Bad top-k file format: {path}")
    if limit is not None:
        rows = rows[:limit]
    return meta, rows


def row_docs(row: dict[str, Any]) -> list[dict[str, Any]]:
    docs = row.get("retrieved_docs") or []
    if not docs and row.get("retrieved_doc") is not None:
        docs = [row["retrieved_doc"]]
    return list(docs)


def build_listwise_prompt(tokenizer: Any, question: str, docs: list[dict[str, Any]], max_doc_words: int) -> str:
    messages = prefix(question, len(docs))
    for idx, doc in enumerate(docs, start=1):
        doc_text = truncate_words(extract_doc_text(doc), max_doc_words)
        messages.append({"role": "user", "content": f"[{idx}] {doc_text}"})
        messages.append({"role": "assistant", "content": f"Received passage [{idx}]."})
    messages.append({"role": "user", "content": post(question, len(docs))})
    return apply_chat_template(tokenizer, messages)


def parse_selected_indices(text: str, num_docs: int) -> list[int]:
    lower = (text or "").lower()
    segment = lower.split("selection:", 1)[1] if "selection:" in lower else lower
    found = []
    for value in re.findall(r"\[(\d+)\]", segment):
        idx = int(value)
        if 1 <= idx <= num_docs and idx not in found:
            found.append(idx)
    return found


@torch.no_grad()
def score_rows(rows: list[dict[str, Any]], tokenizer: Any, model: Any, device: torch.device, args: argparse.Namespace) -> list[dict[str, Any]]:
    prompts = []
    doc_counts = []
    for row in rows:
        docs = row_docs(row)
        doc_counts.append(len(docs))
        prompts.append(build_listwise_prompt(tokenizer, row["question"], docs, args.max_doc_words))

    all_selected: list[list[int]] = []
    for start in tqdm(range(0, len(prompts), args.batch_size), desc="DUS listwise scoring"):
        batch = prompts[start : start + args.batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_len,
        ).to(device)
        generated = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated = generated[:, enc["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for offset, text in enumerate(texts):
            num_docs = doc_counts[start + offset]
            all_selected.append(parse_selected_indices(text, num_docs))

    out_rows = []
    for row, selected_indices in zip(rows, all_selected, strict=True):
        selected_set = set(selected_indices)
        scored_docs = []
        for rank, doc in enumerate(row_docs(row)):
            one_based = rank + 1
            scored_docs.append(
                {
                    "rank": rank,
                    "score": 1.0 if one_based in selected_set else 0.0,
                    "doc": doc,
                    "detail": {"selected_indices": selected_indices},
                }
            )
        out_rows.append({**row, "scored_docs": scored_docs})
    return out_rows


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; pass --overwrite")

    meta, rows = load_rows(args.input, args.limit)
    dataset = args.dataset or meta.get("dataset")
    print(f"[DUS listwise] dataset={dataset} questions={len(rows)} input={args.input}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_selector(args.selector_path, device, args.selector_subfolder)

    start = time.time()
    scored_rows = score_rows(rows, tokenizer, model, device, args)
    selected_counts = [sum(float(x["score"]) >= 0.5 for x in row["scored_docs"]) for row in scored_rows]
    payload = {
        "meta": {
            "input": str(args.input),
            "dataset": dataset,
            "selector": "dus_listwise",
            "num_questions": len(scored_rows),
            "num_docs": int(sum(len(row["scored_docs"]) for row in scored_rows)),
            "score_mean": float(np.mean([x["score"] for row in scored_rows for x in row["scored_docs"]])),
            "details": {
                "selector_path": args.selector_path,
                "variant": "native_listwise_top10",
                "batch_size": args.batch_size,
                "max_new_tokens": args.max_new_tokens,
                "max_len": args.max_len,
                "max_doc_words": args.max_doc_words,
                "elapsed_sec": time.time() - start,
                "avg_selected": float(np.mean(selected_counts)) if selected_counts else 0.0,
                "no_context": int(sum(x == 0 for x in selected_counts)),
            },
        },
        "data": scored_rows,
    }
    dump_json(args.output, payload)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
