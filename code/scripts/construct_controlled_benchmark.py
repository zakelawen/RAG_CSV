from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    DPR_NQ_TRAIN,
    DPR_TRIVIA_TRAIN,
    GPT_API_KEY,
    GPT_API_URL,
    GPT_MODEL,
)
from scripts.step3_annotate import CLASSIFICATION_PROMPT


WORK_DIR = ROOT.parent / "data" / "controlled_construction"
TRAIN_PATH = ROOT.parent / "data" / "controlled" / "train.json"
ANNOTATED_DIR = ROOT.parent / "data" / "annotated"

RAW_FILES = {
    "nq": Path(DPR_NQ_TRAIN),
    "triviaqa": Path(DPR_TRIVIA_TRAIN),
}

DEFAULT_CANDIDATES = {"nq": 1500, "triviaqa": 1600}
DEFAULT_SEED = 20260712
FINAL_EVAL_SIZE = 1500
FINAL_SOURCE_COUNTS = {"nq": 614, "triviaqa": 886}
EXPECTED_INITIAL_SIZE = 736
EXPECTED_RETAINED_SIZE = 685
EXPECTED_NEW_SIZE = 815


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def question_key(value: Any) -> str:
    return normalize_text(value)


def stable_key(item: dict) -> str:
    material = "\n".join(
        [
            str(item.get("source_dataset", "")),
            question_key(item.get("question", "")),
            normalize_text(item.get("retrieved_top1", {}).get("text", "")),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def existing_questions(initial_eval: Path | None = None) -> set[str]:
    paths = [TRAIN_PATH]
    if initial_eval is not None:
        paths.append(initial_eval)
    paths.extend(ANNOTATED_DIR / f"{name}_annotated.json" for name in RAW_FILES)
    seen: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for item in read_json(path):
            key = question_key(item.get("question"))
            if key:
                seen.add(key)
    return seen


def prepare(args: argparse.Namespace) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    excluded = existing_questions(args.initial_eval)
    counts = {"nq": args.nq_candidates, "triviaqa": args.triviaqa_candidates}
    manifest: dict[str, Any] = {
        "seed": args.seed,
        "excluded_unique_questions": len(excluded),
        "candidate_targets": counts,
        "datasets": {},
    }

    for offset, (dataset, raw_path) in enumerate(RAW_FILES.items()):
        raw = read_json(raw_path)
        eligible = []
        local_seen: set[str] = set()
        for original_index, item in enumerate(raw):
            key = question_key(item.get("question"))
            positives = item.get("positive_ctxs") or []
            if not key or key in excluded or key in local_seen or not positives:
                continue
            positive = positives[0]
            if not normalize_text(positive.get("text")):
                continue
            local_seen.add(key)
            eligible.append(
                {
                    "question": item["question"],
                    "answers": item.get("answers", []),
                    "relevant_doc": {
                        "text": positive["text"],
                        "title": positive.get("title", ""),
                    },
                    "source_dataset": dataset,
                    "source_original_index": original_index,
                    "expansion_seed": args.seed,
                }
            )

        rng = random.Random(args.seed + offset)
        rng.shuffle(eligible)
        target = counts[dataset]
        if len(eligible) < target:
            raise RuntimeError(
                f"{dataset}: need {target} unseen candidates, only {len(eligible)} available"
            )
        selected = eligible[:target]
        out = WORK_DIR / f"{dataset}_candidates.json"
        write_json(out, selected)
        manifest["datasets"][dataset] = {
            "raw_count": len(raw),
            "eligible_unseen": len(eligible),
            "selected": len(selected),
            "output": str(out.relative_to(ROOT)),
        }
        print(f"[prepare] {dataset}: eligible={len(eligible)}, selected={len(selected)}")

    write_json(WORK_DIR / "candidate_manifest.json", manifest)


def retrieve(args: argparse.Namespace) -> None:
    from scripts.step2_retrieve import DPRRetriever, load_wiki_dpr

    ds = load_wiki_dpr()
    retriever = DPRRetriever(ds)
    for dataset in RAW_FILES:
        source = WORK_DIR / f"{dataset}_candidates.json"
        output = WORK_DIR / f"{dataset}_retrieved.json"
        candidates = read_json(source)
        completed = read_json(output) if output.exists() else []
        done = {question_key(x.get("question")) for x in completed}
        todo = [x for x in candidates if question_key(x.get("question")) not in done]
        print(f"[retrieve] {dataset}: existing={len(completed)}, todo={len(todo)}")

        for item in tqdm(todo, desc=f"retrieve {dataset}"):
            item = dict(item)
            item["retrieved_top1"] = retriever.retrieve(item["question"], top_k=1)[0]
            completed.append(item)
            if len(completed) % args.save_every == 0:
                write_json(output, completed)
        write_json(output, completed)


def build_prompt(item: dict) -> str:
    return (
        CLASSIFICATION_PROMPT.replace("{question}", item["question"])
        .replace("{answers}", json.dumps(item.get("answers", []), ensure_ascii=False))
        .replace("{document}", item["retrieved_top1"]["text"])
    )


def annotate_one(item: dict, api_key: str, api_url: str, model: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": build_prompt(item)}],
        "temperature": 0,
        "max_tokens": 1000,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    error = "unknown error"
    for attempt in range(4):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            annotation = json.loads(content)
            label = normalize_text(annotation.get("label"))
            if label not in {"relevant", "distracting", "neutral"}:
                raise ValueError(f"invalid label {label!r}")
            result = dict(item)
            result["annotation"] = annotation
            result["annotation_model"] = model
            return result
        except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError) as exc:
            error = str(exc)
            time.sleep(2**attempt)
    result = dict(item)
    result["annotation"] = {"label": "error", "confidence": 0, "rationale": error}
    result["annotation_model"] = model
    return result


def annotate(args: argparse.Namespace) -> None:
    api_key = os.environ.get("GPT_API_KEY") or GPT_API_KEY
    api_url = os.environ.get("GPT_API_URL") or GPT_API_URL
    model = os.environ.get("GPT_MODEL") or GPT_MODEL
    if not api_key:
        raise RuntimeError("GPT_API_KEY is required for the annotate stage")

    for dataset in RAW_FILES:
        source = WORK_DIR / f"{dataset}_retrieved.json"
        output = WORK_DIR / f"{dataset}_annotated.json"
        items = read_json(source)
        completed = read_json(output) if output.exists() else []
        done = {question_key(x.get("question")) for x in completed}
        todo = [x for x in items if question_key(x.get("question")) not in done]
        print(f"[annotate] {dataset}: existing={len(completed)}, todo={len(todo)}")

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(annotate_one, item, api_key, api_url, model): item for item in todo
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"annotate {dataset}"):
                completed.append(future.result())
                if len(completed) % args.save_every == 0:
                    write_json(output, completed)
        completed.sort(key=stable_key)
        write_json(output, completed)
        print("[annotate] labels:", dict(Counter(
            normalize_text(x.get("annotation", {}).get("label")) for x in completed
        )))


def valid_distractor(item: dict) -> bool:
    if normalize_text(item.get("annotation", {}).get("label")) != "distracting":
        return False
    gold = normalize_text(item.get("relevant_doc", {}).get("text"))
    retrieved = normalize_text(item.get("retrieved_top1", {}).get("text"))
    return bool(gold and retrieved and gold != retrieved)


def to_gold_record(item: dict) -> dict:
    return {
        "question": item["question"],
        "answers": item.get("answers", []),
        "relevant_doc": item["relevant_doc"],
        "distracting_doc": item["retrieved_top1"],
        "annotation": item["annotation"],
        "source_dataset": item["source_dataset"],
    }


def valid_controlled_record(item: dict) -> bool:
    gold = normalize_text(item.get("relevant_doc", {}).get("text"))
    distractor = normalize_text(item.get("distracting_doc", {}).get("text"))
    return bool(gold and distractor and gold != distractor)


def finalize(args: argparse.Namespace) -> None:
    if args.initial_eval is None:
        raise ValueError("finalize requires --initial-eval pointing to the 736-question intermediate set")
    initial_eval = read_json(args.initial_eval)
    if len(initial_eval) != EXPECTED_INITIAL_SIZE:
        raise RuntimeError(
            f"expected {EXPECTED_INITIAL_SIZE} inherited examples, found {len(initial_eval)}"
        )

    train_keys = {question_key(x.get("question")) for x in read_json(TRAIN_PATH)}
    retained: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen = set(train_keys)
    for item in initial_eval:
        key = question_key(item.get("question"))
        if not key or key in seen or not valid_controlled_record(item):
            rejected.append(item)
            continue
        retained.append(item)
        seen.add(key)

    if len(retained) != EXPECTED_RETAINED_SIZE or len(rejected) != 51:
        raise RuntimeError(
            "inherited-set audit mismatch: expected 685 retained and 51 rejected, "
            f"found {len(retained)} retained and {len(rejected)} rejected"
        )

    candidates: dict[str, list[dict[str, Any]]] = {}
    for dataset in RAW_FILES:
        annotated = read_json(WORK_DIR / f"{dataset}_annotated.json")
        valid = [
            item for item in annotated
            if valid_distractor(item) and question_key(item.get("question")) not in seen
        ]
        candidates[dataset] = sorted(valid, key=stable_key)

    remaining = FINAL_EVAL_SIZE - len(retained)
    selected_nq = candidates["nq"][:remaining]
    remaining -= len(selected_nq)
    selected_trivia = candidates["triviaqa"][:remaining]
    selected = [to_gold_record(x) for x in selected_nq + selected_trivia]
    reserve = [to_gold_record(x) for x in candidates["triviaqa"][remaining:]]

    if len(selected) != EXPECTED_NEW_SIZE:
        raise RuntimeError(
            f"expected {EXPECTED_NEW_SIZE} new examples, found {len(selected)}"
        )

    selected.sort(key=lambda x: hashlib.sha256(
        (x["source_dataset"] + "\n" + question_key(x["question"])).encode("utf-8")
    ).hexdigest())
    expanded = retained + selected
    write_json(WORK_DIR / "eval_1500.json", expanded)
    write_json(WORK_DIR / "eval_added_815.json", selected)
    write_json(WORK_DIR / "inherited_eval_rejected_51.json", rejected)
    write_json(WORK_DIR / "distractor_reserve.json", reserve)
    write_json(
        WORK_DIR / "finalization_stats.json",
        {
            "old_eval_size": len(initial_eval),
            "old_eval_retained": len(retained),
            "old_eval_rejected": len(rejected),
            "new_selected_size": len(selected),
            "expanded_eval_size": len(expanded),
            "source_distribution": dict(Counter(
                x.get("source_dataset") for x in expanded
            )),
            "selection_note": (
                "All valid NQ distractors used; TriviaQA distractors fill "
                "the remaining capacity."
            ),
            "existing_train_unchanged": True,
        },
    )
    audit(args)


def audit(_: argparse.Namespace) -> None:
    expanded_path = WORK_DIR / "eval_1500.json"
    if not expanded_path.exists():
        raise RuntimeError(f"missing {expanded_path}; run finalize first")
    train = read_json(TRAIN_PATH)
    expanded = read_json(expanded_path)
    train_keys = {question_key(x.get("question")) for x in train}
    eval_keys = [question_key(x.get("question")) for x in expanded]
    overlap = train_keys.intersection(eval_keys)
    duplicate_count = len(eval_keys) - len(set(eval_keys))
    invalid_docs = sum(
        not normalize_text(x.get("relevant_doc", {}).get("text"))
        or not normalize_text(x.get("distracting_doc", {}).get("text"))
        or normalize_text(x.get("relevant_doc", {}).get("text"))
        == normalize_text(x.get("distracting_doc", {}).get("text"))
        for x in expanded
    )
    report = {
        "eval_questions": len(expanded),
        "eval_question_document_pairs": len(expanded) * 2,
        "source_distribution": dict(sorted(Counter(
            x.get("source_dataset", "unknown") for x in expanded
        ).items())),
        "train_eval_question_overlap": len(overlap),
        "duplicate_eval_questions": duplicate_count,
        "invalid_or_identical_document_pairs": invalid_docs,
        "passed": (
            len(expanded) == FINAL_EVAL_SIZE
            and dict(Counter(x.get("source_dataset") for x in expanded))
            == FINAL_SOURCE_COUNTS
            and not overlap
            and not duplicate_count
            and not invalid_docs
        ),
    }
    write_json(WORK_DIR / "audit_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise RuntimeError("expanded eval audit failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "retrieve", "annotate", "finalize", "audit"])
    parser.add_argument("--nq-candidates", type=int, default=DEFAULT_CANDIDATES["nq"])
    parser.add_argument("--triviaqa-candidates", type=int, default=DEFAULT_CANDIDATES["triviaqa"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument(
        "--initial-eval",
        type=Path,
        default=None,
        help="The 736-question intermediate controlled evaluation file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    globals()[arguments.stage](arguments)
