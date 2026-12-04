from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from experiment_common import (
    ARTIFACT_ROOT,
    dump_json,
    evaluate,
    load_data,
    print_eval,
    select_threshold_and_evaluate,
)

SEPER_ROOT = ARTIFACT_ROOT / "third_party" / "seper"
sys.path.insert(0, str(SEPER_ROOT))

from seper.calculate import (
    BRIEF_PROMPTS,
    calculate_uncertainty_soft_batch,
    create_collate_fn,
    make_prompt,
    process_item_for_seper,
)


LOCAL_PATHS = {
    "gemma2b": "google/gemma-2-2b",
    "qwen3_4b": "Qwen/Qwen3-4B-Base",
    "gemma9b": "google/gemma-2-9b",
}

ENV_VARS = {
    "gemma2b": "GEMMA_MODEL_PATH",
    "qwen3_4b": "QWEN3_4B_MODEL_PATH",
    "gemma9b": "GEMMA9B_MODEL_PATH",
}


class EntailmentAdapter:
    def __init__(self, model_name: str, device: torch.device, fuse_bidirectional: bool = False, dtype: str = "float32"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_kwargs = {} if dtype == "float32" else {"torch_dtype": torch.bfloat16}
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **model_kwargs).to(device).eval()
        self.dtype = dtype
        self.device = device
        self.fuse_bidirectional = fuse_bidirectional

    @torch.no_grad()
    def check_implication(self, text1: list[str], text2: list[str], *args: Any, **kwargs: Any):
        try:
            inputs = self.tokenizer(text1, text2, padding=True, truncation=True, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits.float()
            prediction = torch.argmax(torch.softmax(logits, dim=1), dim=1).detach()
            return prediction, logits.detach()
        except torch.OutOfMemoryError:
            if len(text1) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(text1) // 2
            pred_left, logits_left = self.check_implication(text1[:mid], text2[:mid])
            pred_right, logits_right = self.check_implication(text1[mid:], text2[mid:])
            return torch.cat((pred_left, pred_right)), torch.cat((logits_left, logits_right))

    @torch.no_grad()
    def check_implication_bidirectional(self, text1: list[str], text2: list[str]):
        count = len(text1)
        try:
            inputs = self.tokenizer(
                list(text1) + list(text2),
                list(text2) + list(text1),
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits.float().detach()
            prediction = torch.argmax(logits, dim=1).detach()
            return prediction[:count], logits[:count], prediction[count:], logits[count:]
        except torch.OutOfMemoryError:
            if count <= 1:
                raise
            if "inputs" in locals():
                del inputs
            torch.cuda.empty_cache()
            mid = count // 2
            left = self.check_implication_bidirectional(text1[:mid], text2[:mid])
            right = self.check_implication_bidirectional(text1[mid:], text2[mid:])
            return tuple(torch.cat((lhs, rhs)) for lhs, rhs in zip(left, right))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(LOCAL_PATHS))
    p.add_argument("--mode", default="retrieved", choices=("retrieved", "gold_distractor"))
    p.add_argument("--train-path", type=Path, default=None, help="Optional custom retrieved train JSON.")
    p.add_argument("--eval-path", type=Path, default=None, help="Optional custom retrieved eval JSON.")
    p.add_argument("--run-tag", default=None, help="Cache namespace for custom datasets.")
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--gen-batch-size", type=int, default=1)
    p.add_argument(
        "--prompt-batch-size",
        type=int,
        default=1,
        help="Number of questions to generate together; each contributes up to --gen-batch-size samples.",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--nli-device",
        default=None,
        help=(
            "Device for the NLI model (for example cuda:1). "
            "Default: use the same device as the generator."
        ),
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--prompt-type", default="default")
    p.add_argument("--max-context-words", type=int, default=512)
    p.add_argument("--nli-model", default=os.environ.get("NLI_MODEL", "microsoft/deberta-v2-xlarge-mnli"))
    p.add_argument("--nli-batch-size", type=int, default=128)
    p.add_argument("--nli-bidirectional-fused", action="store_true", help="Run both NLI directions in one forward pass.")
    p.add_argument("--nli-dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--output-dir", type=Path, default=ARTIFACT_ROOT / "results" / "seper")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def resolve_model_path(model_id: str) -> str:
    return os.environ.get(ENV_VARS[model_id], LOCAL_PATHS[model_id])


def load_generator(model_path: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()
    return tokenizer, model


def slice_generated(row_ids: torch.Tensor, tokenizer: Any) -> tuple[str, int]:
    ids = row_ids.tolist()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    stop = len(ids)
    for i, tok in enumerate(ids):
        if tok == eos_id or tok == pad_id:
            stop = i
            break
    kept = ids[:stop]
    if not kept and ids:
        kept = ids[:1]
    text = tokenizer.decode(kept, skip_special_tokens=True)
    for marker in ("\n\n\n\n", "\n\n\n", "\n\n", "\n", "Question:", "Context:"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip(), max(len(kept), 1)


@torch.no_grad()
def sample_official_responses(
    prompts: list[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    num_samples: int,
    temperature: float,
    max_new_tokens: int,
    sub_batch_size: int,
    prompt_batch_size: int,
) -> list[list[tuple[str, list[float]]]]:
    all_outputs: list[list[tuple[str, list[float]]]] = []
    for prompt_start in tqdm(range(0, len(prompts), prompt_batch_size), desc="  official sampling", leave=False):
        prompt_batch = prompts[prompt_start : prompt_start + prompt_batch_size]
        batch_outputs: list[list[tuple[str, list[float]]]] = [[] for _ in prompt_batch]
        num_iter = math.ceil(num_samples / sub_batch_size)
        for idx in range(num_iter):
            cur_n = min(sub_batch_size, num_samples - idx * sub_batch_size)
            batch = [prompt for prompt in prompt_batch for _ in range(cur_n)]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            generated = model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                num_return_sequences=1,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            transition_scores = model.compute_transition_scores(
                generated.sequences,
                generated.scores,
                normalize_logits=True,
            )
            gen_ids = generated.sequences[:, enc["input_ids"].shape[1] :]
            for prompt_idx in range(len(prompt_batch)):
                offset = prompt_idx * cur_n
                for row, scores in zip(gen_ids[offset : offset + cur_n], transition_scores[offset : offset + cur_n]):
                    text, n_tokens = slice_generated(row, tokenizer)
                    log_liks = [float(x) for x in scores[:n_tokens].detach().cpu().tolist()]
                    if not log_liks:
                        log_liks = [float(scores[0].detach().cpu())]
                    batch_outputs[prompt_idx].append((text, log_liks))
        all_outputs.extend(batch_outputs)
    return all_outputs

def score_cache_path(args: argparse.Namespace, split: str) -> Path:
    prefix = f"{args.run_tag}_" if args.run_tag else ""
    tag = f"{prefix}{args.mode}_{split}_{args.model}_samples{args.num_samples}"
    return args.output_dir / f"{tag}.scores.json"


def response_cache_path(args: argparse.Namespace, split: str, stage: str) -> Path:
    prefix = f"{args.run_tag}_" if args.run_tag else ""
    tag = f"{prefix}{args.mode}_{split}_{args.model}_samples{args.num_samples}"
    return args.output_dir / f"{tag}.{stage}.responses.pt"


def records_fingerprint(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        payload = [
            record.get("question", ""), record.get("doc_text", ""),
            record.get("answers", []), record.get("label"), record.get("source", ""),
        ]
        digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def generation_cache_config(args: argparse.Namespace, split: str, stage: str) -> dict[str, Any]:
    return {
        "formula": "official_response_cache_v1", "mode": args.mode,
        "split": split, "model": args.model, "stage": stage,
        "num_samples": args.num_samples, "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens, "prompt_type": args.prompt_type,
        "max_context_words": args.max_context_words,
    }


def load_response_cache(path: Path, records: list[dict[str, Any]], args: argparse.Namespace,
                        split: str, stage: str) -> list[list[tuple[str, list[float]]]] | None:
    if not path.exists():
        return None
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("config") != generation_cache_config(args, split, stage):
        print(f"  ignoring incompatible response cache: {path}")
        return None
    if obj.get("records_fingerprint") != records_fingerprint(records):
        print(f"  ignoring response cache for different data: {path}")
        return None
    responses = obj.get("responses")
    if not isinstance(responses, list) or len(responses) != len(records):
        print(f"  ignoring incomplete response cache: {path}")
        return None
    print(f"  loading cached {stage} responses: {path}")
    return responses


def save_response_cache(path: Path, responses: list[list[tuple[str, list[float]]]],
                        records: list[dict[str, Any]], args: argparse.Namespace,
                        split: str, stage: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "config": generation_cache_config(args, split, stage),
        "records_fingerprint": records_fingerprint(records),
        "responses": responses,
    }, tmp)
    tmp.replace(path)
    print(f"  saved {stage} response cache -> {path}")

def load_cached_scores(path: Path) -> list[float] | None:
    if not path.exists():
        return None
    with path.open() as f:
        obj = json.load(f)
    if obj.get("formula") != "official_soft_delta_seper":
        return None
    return [float(x) for x in obj["scores"]]


def build_seper_items(records: list[dict[str, Any]], contexts: list[str], response_batches: list[list[tuple[str, list[float]]]]):
    items = []
    for rec, context, responses in zip(records, contexts, response_batches):
        items.append(
            {
                "question": rec["question"],
                "context": context,
                "answers": rec["answers"],
                "context_label": rec["label"],
                "responses": responses,
            }
        )
    return items


def compute_official_scores(
    records: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    entailment_model: EntailmentAdapter,
    args: argparse.Namespace,
    split: str,
) -> list[float]:
    questions = [r["question"] for r in records]
    contexts = [r["doc_text"] for r in records]
    empty_contexts = [""] * len(records)
    prompts_with = [
        make_prompt(q, context=c, instruction=BRIEF_PROMPTS[args.prompt_type], max_words=args.max_context_words)
        for q, c in zip(questions, contexts)
    ]
    prompts_empty = [
        make_prompt(q, context="", instruction=BRIEF_PROMPTS[args.prompt_type], max_words=args.max_context_words)
        for q in questions
    ]

    with_cache = response_cache_path(args, split, "with_context")
    responses_with = load_response_cache(with_cache, records, args, split, "with_context")
    if responses_with is None:
        print(f"  WITH context: {len(prompts_with)} prompts x {args.num_samples}")
        responses_with = sample_official_responses(
            prompts_with, tokenizer, model, device, args.num_samples,
            args.temperature, args.max_new_tokens, args.gen_batch_size, args.prompt_batch_size,
        )
        save_response_cache(with_cache, responses_with, records, args, split, "with_context")

    empty_cache = response_cache_path(args, split, "empty_context")
    responses_empty = load_response_cache(empty_cache, records, args, split, "empty_context")
    if responses_empty is None:
        print(f"  EMPTY context: {len(prompts_empty)} prompts x {args.num_samples}")
        responses_empty = sample_official_responses(
            prompts_empty, tokenizer, model, device, args.num_samples,
            args.temperature, args.max_new_tokens, args.gen_batch_size, args.prompt_batch_size,
        )
        save_response_cache(empty_cache, responses_empty, records, args, split, "empty_context")

    with_items = build_seper_items(records, contexts, responses_with)
    empty_items = build_seper_items(records, empty_contexts, responses_empty)
    keys = ["question", "response_text", "answers", "likelihood", "context_label", "log_liks_agg", "context"]
    collate = create_collate_fn(keys)
    seper_input = collate(
        [process_item_for_seper(item) for item in with_items]
        + [process_item_for_seper(item) for item in empty_items]
    )
    print("  official SePer soft calculation")
    sepers = calculate_uncertainty_soft_batch(
        seper_input,
        entailment_model,
        computation_chunk_size=args.nli_batch_size,
        show_progress=True,
        progress_desc=f"  NLI {args.mode}/{split}",
    )
    with_scores = np.asarray(sepers[: len(records)], dtype=float)
    empty_scores = np.asarray(sepers[len(records) :], dtype=float)
    return (with_scores - empty_scores).tolist()


def compute_or_load_split(
    split: str,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    entailment_model: EntailmentAdapter,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[float]]:
    custom_path = args.train_path if split == "train" else args.eval_path
    if custom_path is not None:
        if args.mode != "retrieved":
            raise ValueError("custom paths require --mode retrieved")
        from dus_utilityqwen_baseline import load_custom_retrieved
        records = load_custom_retrieved(custom_path, args.limit)
    else:
        records = load_data(split, args.mode, args.limit)
    path = score_cache_path(args, split)
    if path.exists() and not args.overwrite:
        print(f"[SePer-official] loading cached {split} scores: {path}")
        cached = load_cached_scores(path)
        if cached is not None and len(cached) == len(records):
            return records, cached
        raise SystemExit(f"cached score count/formula does not match records: {path}")

    print(f"[SePer-official] computing {split}: {len(records)} records")
    scores = compute_official_scores(records, tokenizer, model, device, entailment_model, args, split)
    dump_json(
        path,
        {
            "method": "seper_semantic_perplexity_reduction",
            "formula": "official_soft_delta_seper",
            "split": split,
            "mode": args.mode,
            "model": args.model,
            "scores": scores,
            "labels": [int(r["label"]) for r in records],
            "sources": [r["source"] for r in records],
            "config": {
                "num_samples": args.num_samples,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "gen_batch_size": args.gen_batch_size,
                "prompt_batch_size": args.prompt_batch_size,
                "prompt_type": args.prompt_type,
                "max_context_words": args.max_context_words,
                "nli_model": args.nli_model,
                "nli_batch_size": args.nli_batch_size,
                "nli_dtype": args.nli_dtype,
                "limit": args.limit,
            },
        },
    )
    print(f"[SePer-official] saved {split} scores -> {path}")
    return records, scores


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    nli_device = torch.device(
        (args.nli_device or args.device) if torch.cuda.is_available() else "cpu"
    )
    model_path = resolve_model_path(args.model)

    print(f"[SePer-official] model={args.model} path={model_path}")
    print(f"[SePer-official] mode={args.mode} device={device} samples={args.num_samples}")
    print(f"[SePer-official] official checkout: {SEPER_ROOT}")
    print(f"[SePer-official] nli={args.nli_model} nli_device={nli_device}")

    tokenizer, model = load_generator(model_path, device)
    entailment_model = EntailmentAdapter(
        args.nli_model,
        nli_device,
        fuse_bidirectional=args.nli_bidirectional_fused,
        dtype=args.nli_dtype,
    )

    train_records, train_scores = compute_or_load_split("train", tokenizer, model, device, entailment_model, args)
    eval_records, eval_scores = compute_or_load_split("eval", tokenizer, model, device, entailment_model, args)

    result = select_threshold_and_evaluate(
        train_scores,
        [int(r["label"]) for r in train_records],
        eval_scores,
        [int(r["label"]) for r in eval_records],
        [r["source"] for r in eval_records],
        train_sources=[r["source"] for r in train_records],
    )

    print("\n=== Official-formula SePer Eval Results ===")
    print_eval(result["eval"])

    zero_threshold_eval = evaluate(
        eval_scores,
        [int(r["label"]) for r in eval_records],
        [r["source"] for r in eval_records],
        threshold=0.0,
        direction="greater",
    )

    prefix = f"{args.run_tag}_" if args.run_tag else ""
    summary_path = args.output_dir / f"{prefix}{args.mode}_{args.model}_samples{args.num_samples}_summary.json"
    dump_json(
        summary_path,
        {
            "method": "seper_semantic_perplexity_reduction",
            "formula": "official_soft_delta_seper",
            "note": "ORACLE/reference-answer-dependent baseline; official SePer soft formula adapted to our binary classification protocol.",
            "reference_answer_dependent": True,
            "official_code_dir": str(SEPER_ROOT),
            "mode": args.mode,
            "model": args.model,
            "model_path": model_path,
            "config": {
                "num_samples": args.num_samples,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
                "gen_batch_size": args.gen_batch_size,
                "prompt_batch_size": args.prompt_batch_size,
                "prompt_type": args.prompt_type,
                "max_context_words": args.max_context_words,
                "nli_model": args.nli_model,
                "nli_batch_size": args.nli_batch_size,
                "nli_dtype": args.nli_dtype,
                "limit": args.limit,
            },
            "zero_threshold_eval": zero_threshold_eval,
            **result,
        },
    )
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
