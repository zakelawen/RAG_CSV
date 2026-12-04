from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PROJECT_ROOT
sys.path.insert(0, str(ARTIFACT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))

from experiment_common import extract_doc_text
from qa.evaluate import get_answers, normalize_answer

SELECTORS = ('dpr', 'answer_oracle', 'qwen25', 'dus', 'cross_encoder', 'crag')
DEFAULT_QWEN25 = "Qwen/Qwen2.5-7B-Instruct"
QWEN25_SYSTEM = (
    "You are a strict evidence assessor for question answering. Judge the "
    "UTILITY of a passage: whether it contains sufficient evidence to help "
    "produce the correct answer to the question. Utility is stronger than "
    "topical relevance: a passage can be about the same topic yet lack the "
    "evidence needed to answer. Answer with a single word: Yes or No."
)
QWEN25_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Passage:\n{passage}\n\n"
    "Does this passage have utility for answering the question "
    "(i.e., does it contain evidence sufficient to derive the correct answer)? "
    "Answer Yes or No."
)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Top-k retrieval file from prepare_top10_retrieval.py")
    p.add_argument("--selector", required=True, choices=SELECTORS)
    p.add_argument("--dataset", default=None, help="Override dataset name in output meta")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")


    p.add_argument("--qwen25-model", default=DEFAULT_QWEN25)
    p.add_argument("--qwen25-device", default="cuda:0")
    p.add_argument("--qwen25-batch-size", type=int, default=8)
    p.add_argument("--qwen25-max-len", type=int, default=1024)
    p.add_argument("--qwen25-local-files-only", action="store_true")

    p.add_argument("--dus-selector-path", default=None)
    p.add_argument("--dus-selector-subfolder", default=None)
    p.add_argument("--dus-device", default="cuda:0")
    p.add_argument("--dus-batch-size", type=int, default=8)
    p.add_argument("--dus-num-samples", type=int, default=1)
    p.add_argument("--dus-temperature", type=float, default=0.0)
    p.add_argument("--dus-max-new-tokens", type=int, default=256)
    p.add_argument("--dus-max-len", type=int, default=2048)

    p.add_argument("--cross-encoder-model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    p.add_argument("--cross-encoder-batch-size", type=int, default=32)

    p.add_argument("--crag-model", default=str(PROJECT_ROOT / "CRAG/model"))
    p.add_argument("--crag-device", default="cuda:0")
    p.add_argument("--crag-batch-size", type=int, default=64)
    return p.parse_args()


def load_topk(path: Path, limit: int | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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


def flatten_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = []
    for qidx, row in enumerate(rows):
        docs = row.get("retrieved_docs") or []
        if not docs and row.get("retrieved_doc") is not None:
            docs = [row["retrieved_doc"]]
        for rank, doc in enumerate(docs):
            flat.append(
                {
                    "qidx": qidx,
                    "rank": rank,
                    "question": row["question"],
                    "answers": row.get("answers", []),
                    "doc": doc,
                    "doc_text": extract_doc_text(doc),
                }
            )
    return flat


def answer_oracle_score(question: str, answers: Any, doc_text: str) -> float:
    norm_doc = normalize_answer(doc_text)
    for ans in get_answers({"answers": answers}):
        norm_ans = normalize_answer(ans)
        if norm_ans and norm_ans in norm_doc:
            return 1.0
    return 0.0


def score_dpr(flat: list[dict[str, Any]]) -> list[float]:
    return [float((x["doc"] or {}).get("score", 0.0)) for x in flat]


def score_answer_oracle(flat: list[dict[str, Any]]) -> list[float]:
    return [answer_oracle_score(x["question"], x["answers"], x["doc_text"]) for x in flat]




def first_token_ids(tokenizer: Any, words: list[str]) -> list[int]:
    ids = set()
    for word in words:
        for variant in (word, " " + word):
            toks = tokenizer(variant, add_special_tokens=False).input_ids
            if toks:
                ids.add(int(toks[0]))
    return list(ids)


def score_qwen25(flat: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[float], dict[str, Any]]:
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.qwen25_device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.qwen25_model,
        local_files_only=args.qwen25_local_files_only,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.qwen25_model,
        torch_dtype=torch.bfloat16,
        local_files_only=args.qwen25_local_files_only,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    yes_ids = torch.tensor(first_token_ids(tokenizer, ["Yes", "yes", "YES"]), device=device)
    no_ids = torch.tensor(first_token_ids(tokenizer, ["No", "no", "NO"]), device=device)
    prompts = []
    for rec in flat:
        messages = [
            {"role": "system", "content": QWEN25_SYSTEM},
            {
                "role": "user",
                "content": QWEN25_USER_TEMPLATE.format(
                    question=rec["question"],
                    passage=rec["doc_text"],
                ),
            },
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    scores: list[float] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(prompts), args.qwen25_batch_size), desc="qwen25_judge"):
            batch = prompts[start : start + args.qwen25_batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.qwen25_max_len,
            ).to(device)
            logits = model(**encoded).logits[:, -1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
            lse_yes = torch.logsumexp(logp[:, yes_ids], dim=-1)
            lse_no = torch.logsumexp(logp[:, no_ids], dim=-1)
            scores.extend(torch.sigmoid(lse_yes - lse_no).detach().cpu().numpy().astype(float).tolist())
    return scores, {
        "model": "Qwen2.5-7B-Instruct",
        "model_path": args.qwen25_model,
        "device": str(device),
        "batch_size": args.qwen25_batch_size,
        "max_len": args.qwen25_max_len,
    }


def score_dus(flat: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[float], dict[str, Any]]:
    import torch
    from dus_utilityqwen_baseline import (
        DEFAULT_SELECTOR,
        DEFAULT_SELECTOR_SUBFOLDER,
        load_selector,
        score_records,
    )

    class DusArgs:
        pass

    dus_args = DusArgs()
    dus_args.batch_size = args.dus_batch_size
    dus_args.num_samples = args.dus_num_samples
    dus_args.temperature = args.dus_temperature
    dus_args.max_new_tokens = args.dus_max_new_tokens
    dus_args.max_len = args.dus_max_len
    selector_path = args.dus_selector_path or DEFAULT_SELECTOR
    device = torch.device(args.dus_device if torch.cuda.is_available() else "cpu")
    selector_subfolder = args.dus_selector_subfolder or DEFAULT_SELECTOR_SUBFOLDER
    tokenizer, model = load_selector(selector_path, device, selector_subfolder)
    records = [{"question": x["question"], "doc_text": x["doc_text"]} for x in flat]
    scores = score_records(records, tokenizer, model, device, dus_args)
    return [float(x) for x in scores], {"selector_path": selector_path, "device": str(device)}


def score_cross_encoder(flat: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[float], dict[str, Any]]:
    pairs = [(x["question"], x["doc_text"]) for x in flat]
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(args.cross_encoder_model)
        scores = model.predict(pairs, batch_size=args.cross_encoder_batch_size, show_progress_bar=True)
        return [float(x) for x in np.asarray(scores).reshape(-1).tolist()], {
            "model": args.cross_encoder_model,
            "backend": "sentence_transformers",
        }
    except ModuleNotFoundError:
        import torch
        from tqdm.auto import tqdm
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.cross_encoder_model, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(args.cross_encoder_model, local_files_only=True).to(device)
        model.eval()
        scores: list[float] = []
        with torch.inference_mode():
            for start in tqdm(range(0, len(pairs), args.cross_encoder_batch_size), desc="cross_encoder"):
                batch = pairs[start : start + args.cross_encoder_batch_size]
                encoded = tokenizer(
                    [q for q, _ in batch],
                    [d for _, d in batch],
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                logits = model(**encoded).logits.detach().float().cpu().numpy()
                scores.extend(float(x) for x in np.asarray(logits).reshape(len(batch), -1)[:, 0].tolist())
        return scores, {"model": args.cross_encoder_model, "backend": "transformers", "device": str(device)}


def score_crag(flat: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[float], dict[str, Any]]:
    import torch
    from tqdm.auto import tqdm
    from transformers import T5ForSequenceClassification, T5Tokenizer

    device = torch.device(args.crag_device if torch.cuda.is_available() else "cpu")
    tokenizer = T5Tokenizer.from_pretrained(args.crag_model, local_files_only=True)
    model = T5ForSequenceClassification.from_pretrained(
        args.crag_model, num_labels=1, local_files_only=True
    ).to(device).eval()
    texts = [x["question"] + " [SEP] " + x["doc_text"] for x in flat]
    scores: list[float] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), args.crag_batch_size), desc="crag_evaluator"):
            encoded = tokenizer(
                texts[start:start + args.crag_batch_size], return_tensors="pt",
                padding="max_length", truncation=True, max_length=512,
            ).to(device)
            scores.extend(model(**encoded).logits[:, 0].float().cpu().tolist())
    return [float(x) for x in scores], {
        "model": args.crag_model, "device": str(device), "batch_size": args.crag_batch_size,
    }


def attach_scores(rows: list[dict[str, Any]], flat: list[dict[str, Any]], scores: list[float], extra: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    cursor = 0
    for qidx, row in enumerate(rows):
        docs = row.get("retrieved_docs") or []
        if not docs and row.get("retrieved_doc") is not None:
            docs = [row["retrieved_doc"]]
        scored_docs = []
        for rank, doc in enumerate(docs):
            rec = flat[cursor]
            assert rec["qidx"] == qidx and rec["rank"] == rank
            detail = {}
            if "parsed" in extra:
                detail["parsed"] = extra["parsed"][cursor]
            if "errors" in extra and extra["errors"][cursor]:
                detail["error"] = extra["errors"][cursor]
            scored_docs.append({"rank": rank, "score": float(scores[cursor]), "doc": doc, "detail": detail})
            cursor += 1
        out.append({**row, "scored_docs": scored_docs})
    return out


def main() -> None:
    args = parse_args()
    if args.output is None:
        stem = args.input.stem
        args.output = ARTIFACT_ROOT / "results" / "top10_context" / "scores" / f"{stem}_{args.selector}_scores.json"
    if args.output.exists() and not args.overwrite:
        print(f"[skip completed] {args.output}")
        return

    meta, rows = load_topk(args.input, args.limit)
    flat = flatten_rows(rows)
    print(f"[score] selector={args.selector} questions={len(rows)} docs={len(flat)}")

    details: dict[str, Any] = {}
    if args.selector == "dpr":
        scores = score_dpr(flat)
    elif args.selector == "answer_oracle":
        scores = score_answer_oracle(flat)
    elif args.selector == "qwen25":
        scores, details = score_qwen25(flat, args)
    elif args.selector == "dus":
        scores, details = score_dus(flat, args)
    elif args.selector == "cross_encoder":
        scores, details = score_cross_encoder(flat, args)
    elif args.selector == "crag":
        scores, details = score_crag(flat, args)
    else:
        raise ValueError(args.selector)

    scored_rows = attach_scores(rows, flat, scores, details)
    score_values = np.asarray(scores, dtype=float)
    payload = {
        "meta": {
            "input": str(args.input),
            "dataset": args.dataset or meta.get("dataset"),
            "selector": args.selector,
            "num_questions": len(rows),
            "num_docs": len(flat),
            "score_mean": float(score_values.mean()) if len(score_values) else None,
            "score_min": float(score_values.min()) if len(score_values) else None,
            "score_max": float(score_values.max()) if len(score_values) else None,
            "details": {k: v for k, v in details.items() if k not in {"parsed", "errors"}},
        },
        "data": scored_rows,
    }
    dump_json(args.output, payload)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
