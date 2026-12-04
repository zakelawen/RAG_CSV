from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = ROOT
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ARTIFACT_ROOT / "third_party" / "seper"),
    str(ROOT),
]

from seper.calculate import (
    BRIEF_PROMPTS,
    calculate_uncertainty_soft_batch,
    create_collate_fn,
    make_prompt,
    process_item_for_seper,
)
from seper_official_classification_baseline import (
    EntailmentAdapter,
    load_generator,
    resolve_model_path,
    sample_official_responses,
)
from top10_score_contexts import attach_scores, dump_json, flatten_rows, load_topk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--dataset", choices=("nq", "triviaqa", "popqa"), required=True)
    p.add_argument("--model", choices=("gemma2b", "qwen3_4b", "gemma9b"), required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--cache-dir", type=Path, default=ARTIFACT_ROOT / "results/top10_context/seper_cache")
    p.add_argument("--limit", type=int)
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--gen-batch-size", type=int, default=10)
    p.add_argument("--prompt-batch-size", type=int, default=4)
    p.add_argument("--prompt-type", default="default", choices=sorted(BRIEF_PROMPTS))
    p.add_argument("--max-context-words", type=int, default=512)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--nli-device", default="cuda:1")
    p.add_argument("--nli-model", default=os.environ.get("NLI_MODEL", "microsoft/deberta-v2-xlarge-mnli"))
    p.add_argument("--nli-batch-size", type=int, default=128)
    p.add_argument("--nli-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument(
        "--nli-bidirectional-fused",
        action="store_true",
        help="Fuse response->answer and answer->response into one NLI call.",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def fingerprint(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in records:
        keep = {key: row.get(key) for key in ("qidx", "rank", "question", "answers", "doc_text")}
        digest.update(json.dumps(keep, ensure_ascii=False, sort_keys=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def response_config(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    return {
        "format": "seper_top10_responses_v1", "dataset": args.dataset, "model": args.model,
        "stage": stage, "num_samples": args.num_samples, "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens, "prompt_type": args.prompt_type,
        "max_context_words": args.max_context_words,
    }


def cache_path(args: argparse.Namespace, stage: str, start: int, end: int, suffix: str) -> Path:
    limit = f"_limit{args.limit}" if args.limit is not None else ""
    name = f"{args.dataset}_{args.model}_samples{args.num_samples}{limit}_{stage}_{start:06d}_{end:06d}.{suffix}"
    return args.cache_dir / name


def sample_stage(records: list[dict[str, Any]], stage: str, tokenizer: Any, model: Any,
                 device: torch.device, args: argparse.Namespace) -> list[list[tuple[str, list[float]]]]:
    output = []
    instruction = BRIEF_PROMPTS[args.prompt_type]
    for start in range(0, len(records), args.chunk_size):
        end = min(start + args.chunk_size, len(records))
        chunk = records[start:end]
        path = cache_path(args, stage, start, end, "pt")
        responses = None
        if path.exists() and not args.overwrite:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            if (obj.get("config") == response_config(args, stage)
                    and obj.get("fingerprint") == fingerprint(chunk)
                    and len(obj.get("responses", [])) == len(chunk)):
                responses = obj["responses"]
                print(f"  [reuse {stage}] {path.name}")
        if responses is None:
            prompts = [
                make_prompt(row["question"], context=row.get("doc_text", ""),
                            instruction=instruction, max_words=args.max_context_words)
                for row in chunk
            ]
            print(f"  [{stage}] records {start}:{end} x {args.num_samples}")
            responses = sample_official_responses(
                prompts, tokenizer, model, device, args.num_samples, args.temperature,
                args.max_new_tokens, args.gen_batch_size, args.prompt_batch_size,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".pt.tmp")
            torch.save({"config": response_config(args, stage), "fingerprint": fingerprint(chunk),
                        "responses": responses}, tmp)
            tmp.replace(path)
            print(f"  [saved {stage}] {path.name}")
        output.extend(responses)
    return output


def items(records: list[dict[str, Any]], responses: list[list[tuple[str, list[float]]]]) -> list[dict[str, Any]]:
    return [{
        "question": row["question"], "context": row.get("doc_text", ""),
        "answers": row.get("answers", []), "context_label": 1, "responses": sampled,
    } for row, sampled in zip(records, responses)]


def calculate_seper(records: list[dict[str, Any]], responses: list[list[tuple[str, list[float]]]],
                    nli: EntailmentAdapter, args: argparse.Namespace, description: str) -> list[float]:
    keys = ["question", "response_text", "answers", "likelihood", "context_label", "log_liks_agg", "context"]
    collate = create_collate_fn(keys)
    prepared = items(records, responses)
    values = calculate_uncertainty_soft_batch(
        collate([process_item_for_seper(item) for item in prepared]), nli,
        computation_chunk_size=args.nli_batch_size, show_progress=True,
        progress_desc=description,
    )
    return np.asarray(values, dtype=float).tolist()


def load_or_calculate_seper_chunk(
    records: list[dict[str, Any]],
    responses: list[list[tuple[str, list[float]]]],
    stage: str,
    start: int,
    end: int,
    nli: EntailmentAdapter,
    args: argparse.Namespace,
) -> list[float]:
    path = cache_path(args, stage, start, end, "json")
    nli_config = {
        "model": args.nli_model,
        "dtype": args.nli_dtype,
        "bidirectional_fused": args.nli_bidirectional_fused,
    }
    values = None
    if path.exists() and not args.overwrite:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if (obj.get("formula") == "official_soft_seper_v2"
                and obj.get("nli_config") == nli_config
                and obj.get("fingerprint") == fingerprint(records)
                and len(obj.get("values", [])) == len(records)):
            values = [float(value) for value in obj["values"]]
            print(f"  [reuse {stage}] {path.name}")
    if values is None:
        print(f"  [{stage}] records {start}:{end}")
        values = calculate_seper(
            records,
            responses,
            nli,
            args,
            description=f"  NLI {stage} {args.dataset}/{args.model}",
        )
        dump_json(path, {
            "formula": "official_soft_seper_v2",
            "nli_config": nli_config,
            "fingerprint": fingerprint(records),
            "values": values,
        })
        print(f"  [saved {stage}] {path.name}")
    return values


def main() -> None:
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    args.output = args.output or (
        ARTIFACT_ROOT / "results/top10_context/scores"
        / f"test_retrieval_top10_{args.dataset}_seper_{args.model}_scores.json"
    )
    if args.output.exists() and not args.overwrite:
        print(f"[skip completed] {args.output}")
        return

    meta, rows = load_topk(args.input, args.limit)
    flat = flatten_rows(rows)
    docs = [{
        "qidx": row["qidx"], "rank": row["rank"], "question": row["question"],
        "answers": row.get("answers", []), "doc_text": row["doc_text"],
    } for row in flat]
    questions = [{
        "qidx": qidx, "question": row["question"], "answers": row.get("answers", []), "doc_text": "",
    } for qidx, row in enumerate(rows)]
    print(f"[SePer Top-10] dataset={args.dataset} model={args.model} questions={len(rows)} docs={len(docs)}")
    print("[SePer Top-10] reference-answer-dependent oracle; retain delta-SePer > 0")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    nli_device = torch.device(args.nli_device if torch.cuda.is_available() else "cpu")
    model_path = resolve_model_path(args.model)
    tokenizer, generator = load_generator(model_path, device)
    empty_responses = sample_stage(questions, "empty_context", tokenizer, generator, device, args)
    with_responses = sample_stage(docs, "with_context", tokenizer, generator, device, args)
    del generator
    if device == nli_device and torch.cuda.is_available():
        torch.cuda.empty_cache()
    nli = EntailmentAdapter(
        args.nli_model,
        nli_device,
        fuse_bidirectional=args.nli_bidirectional_fused,
        dtype=args.nli_dtype,
    )

    empty_values = []
    for start in range(0, len(questions), args.chunk_size):
        end = min(start + args.chunk_size, len(questions))
        empty_values.extend(load_or_calculate_seper_chunk(
            questions[start:end], empty_responses[start:end],
            "empty_scores", start, end, nli, args,
        ))

    with_values = []
    for start in range(0, len(docs), args.chunk_size):
        end = min(start + args.chunk_size, len(docs))
        with_values.extend(load_or_calculate_seper_chunk(
            docs[start:end], with_responses[start:end],
            "with_scores", start, end, nli, args,
        ))

    scores = [
        float(with_value - empty_values[row["qidx"]])
        for row, with_value in zip(docs, with_values)
    ]

    scored_rows = attach_scores(rows, flat, scores, {})
    values = np.asarray(scores, dtype=float)
    counts = [sum(float(doc["score"]) > 0 for doc in row["scored_docs"]) for row in scored_rows]
    dump_json(args.output, {
        "meta": {
            "input": str(args.input), "dataset": args.dataset or meta.get("dataset"),
            "selector": f"seper_{args.model}", "method": "official_soft_delta_seper",
            "reference_answer_dependent": True, "oracle": True,
            "selection_threshold": 0.0, "selection_rule": "positive_delta_seper",
            "model": args.model, "model_path": model_path, "num_questions": len(rows),
            "num_docs": len(flat), "num_samples": args.num_samples,
            "score_mean": float(values.mean()) if len(values) else None,
            "score_min": float(values.min()) if len(values) else None,
            "score_max": float(values.max()) if len(values) else None,
            "avg_positive_docs": float(np.mean(counts)) if counts else None,
            "num_no_positive_docs": int(sum(count == 0 for count in counts)),
            "nli_model": args.nli_model,
            "nli_dtype": args.nli_dtype,
            "nli_batch_size": args.nli_batch_size,
            "nli_bidirectional_fused": args.nli_bidirectional_fused,
            "empty_context_nli_reused_per_question": True,
            "num_nli_seper_items": len(docs) + len(questions),
            "note": "Answer-aware oracle; positive-utility passages feed downstream Standard RAG.",
        },
        "data": scored_rows,
    })
    print(f"[saved final scores] {args.output}")


if __name__ == "__main__":
    main()
