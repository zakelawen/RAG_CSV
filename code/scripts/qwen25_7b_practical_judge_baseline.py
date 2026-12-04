import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from experiment_common import (
    dump_json,
    load_data,
    select_threshold_and_evaluate,
    print_eval,
)

DEFAULT_JUDGE = os.environ.get(
    "UTILITY_JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct"
)

JUDGE_SYSTEM = (
    "You are a strict evidence assessor for question answering. Judge the "
    "UTILITY of a passage: whether it contains sufficient evidence to help "
    "produce the correct answer to the question. Utility is stronger than "
    "topical relevance: a passage can be about the same topic yet lack the "
    "evidence needed to answer. Answer with a single word: Yes or No."
)

JUDGE_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Passage:\n{passage}\n\n"
    "Does this passage have utility for answering the question "
    "(i.e., does it contain evidence sufficient to derive the correct answer)? "
    "Answer Yes or No."
)


def first_token_ids(tokenizer, words):
    ids = set()
    for w in words:
        for variant in (w, " " + w):
            toks = tokenizer(variant, add_special_tokens=False).input_ids
            if toks:
                ids.add(toks[0])
    return list(ids)


@torch.no_grad()
def score_batch(records, tokenizer, model, device, yes_ids, no_ids,
                batch_size, max_len):
    prompts = []
    for r in records:
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER_TEMPLATE.format(
                question=r["question"], passage=r["doc_text"])},
        ]
        prompts.append(tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True))

    yes_ids_t = torch.tensor(yes_ids, device=device)
    no_ids_t = torch.tensor(no_ids, device=device)
    scores = np.zeros(len(records), dtype=float)

    for i in tqdm(range(0, len(prompts), batch_size), desc="  judging", leave=False):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_len).to(device)
        logits = model(**enc).logits
        last = logits[:, -1, :]
        logp = torch.log_softmax(last.float(), dim=-1)
        lse_yes = torch.logsumexp(logp[:, yes_ids_t], dim=-1)
        lse_no = torch.logsumexp(logp[:, no_ids_t], dim=-1)
        p_yes = torch.sigmoid(lse_yes - lse_no)
        scores[i:i + len(batch)] = p_yes.cpu().numpy()
    return scores


def parse_args():
    p = argparse.ArgumentParser(description="LLM utility-judgment baseline")
    p.add_argument("--mode", default="retrieved", choices=["retrieved", "gold_distractor"])
    p.add_argument("--judge_model", default=DEFAULT_JUDGE)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def maybe_limit(recs, limit):
    return recs if limit is None else recs[:limit]


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    judge_tag = "Qwen2_5-7B-Instruct"

    out_dir = ARTIFACT_ROOT / "results" / "qwen25_7b_judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "retrieved" else "gold_distractor_"
    out_path = out_dir / f"utility_judge_{suffix}{judge_tag}_summary.json"

    print(f"[UtilityJudge] judge={args.judge_model} device={device}")
    print("Loading judge model ...")
    tok = AutoTokenizer.from_pretrained(args.judge_model, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.judge_model, torch_dtype=torch.bfloat16, local_files_only=True, trust_remote_code=True).to(device).eval()

    yes_ids = first_token_ids(tok, ["Yes", "yes", "YES"])
    no_ids = first_token_ids(tok, ["No", "no", "NO"])
    print(f"  yes_ids={yes_ids}  no_ids={no_ids}")

    print("Loading data ...")
    train = maybe_limit(load_data("train", args.mode), args.limit)
    eval_ = maybe_limit(load_data("eval", args.mode), args.limit)
    print(f"  train={len(train)}  eval={len(eval_)}")

    print("Scoring eval ...")
    eval_scores = score_batch(eval_, tok, model, device, yes_ids, no_ids,
                              args.batch_size, args.max_len)
    print("Scoring train ...")
    train_scores = score_batch(train, tok, model, device, yes_ids, no_ids,
                               args.batch_size, args.max_len)

    res = select_threshold_and_evaluate(
        train_scores, [r["label"] for r in train],
        eval_scores, [r["label"] for r in eval_], [r["source"] for r in eval_],
        train_sources=[r["source"] for r in train],
    )

    print("\n=== Utility-Judge Eval Results ===")
    print_eval(res["eval"])

    output = {
        "method": "qwen25_7b_practical_utility_judge_nexttoken",
        "note": "Answer-free prompted practical LLM utility judge; score is normalized next-token P(Yes).",
        "judge_model": "Qwen2.5-7B-Instruct",
        "judge_model_path": args.judge_model,
        "mode": args.mode,
        "config": {"batch_size": args.batch_size, "max_len": args.max_len,
                   "limit": args.limit},
        **res,
    }
    dump_json(out_path, output)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
