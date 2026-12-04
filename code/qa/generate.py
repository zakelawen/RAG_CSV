import argparse
import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csv_rag.common import CONFIG, ROOT, load_json, model_source, save_json
from csv_rag.data import doc_text

QA = CONFIG["qa"]


def build_prompt(question, context):
    if context is None:
        return f"Question: {question}\nAnswer:"
    return f"Document: {context}\n\nQuestion: {question}\nAnswer:"


def clean_prediction(text):
    text = text.strip()
    if "\n" in text:
        text = text.split("\n", 1)[0].strip()
    for marker in ("Question:", "Document:", "Answer:"):
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    return text.strip()


def load_rows(path):
    obj = load_json(path)
    if isinstance(obj, dict) and "data" in obj:
        return obj["data"]
    return obj


def docs_for_row(row):
    if row.get("scored_docs"):
        return row["scored_docs"]
    docs = row.get("retrieved_docs") or []
    if not docs and row.get("retrieved_doc") is not None:
        docs = [row["retrieved_doc"]]
    return [{"rank": i, "score": float((doc or {}).get("score", 0.0)), "doc": doc, "detail": {}} for i, doc in enumerate(docs)]


def select_docs(docs, job):
    rule, threshold = job["rule"], float(job.get("threshold", QA["threshold"]))
    less = job.get("score_direction", "greater") == "less"
    score = lambda x: float(x.get("score", 0.0))
    if rule == "none":
        selected = []
    elif rule == "top10":
        selected = docs[:QA["max_context_docs"]]
    elif rule == "top1":
        selected = docs[:1]
    elif rule in ("score_threshold", "score_threshold_or_top1"):
        selected = [x for x in docs if (score(x) <= threshold if less else score(x) >= threshold)]
        if rule == "score_threshold_or_top1" and not selected and docs:
            selected = [min(docs, key=score) if less else max(docs, key=score)]
    elif rule == "score_topk":
        selected = sorted(docs, key=score, reverse=not less)[:int(job.get("select_top_k", 1))]
    else:
        raise ValueError(rule)
    selected = sorted(selected, key=lambda x: int(x.get("rank", 0)))
    return selected[:QA["max_context_docs"]]


def truncate_words(text, max_words):
    words = text.split()
    return " ".join(words[:max_words]) if max_words and len(words) > max_words else text


def build_context(selected):
    if not selected:
        return None
    return "\n\n".join(f"[{i}] {truncate_words(doc_text(x['doc']), QA['max_doc_words'])}" for i, x in enumerate(selected, 1))


def output_name(model, job):
    selector = job["selector_name"].strip().replace("-", "_")
    if not re.fullmatch(r"[A-Za-z0-9_]+", selector):
        raise ValueError(selector)
    threshold = str(float(job.get("threshold", QA["threshold"]))).replace(".", "p")
    top_k = f"_k{job['select_top_k']}" if job["rule"] == "score_topk" else ""
    return f"{model}_{job['dataset']}_{selector}_{job['rule']}{top_k}_thr{threshold}.json"


def prepare(job):
    rows = load_rows(ROOT / job["input"] if not Path(job["input"]).is_absolute() else Path(job["input"]))
    items, prompts = [], []
    for idx, row in enumerate(rows):
        docs = docs_for_row(row)
        selected = select_docs(docs, job)
        prompts.append(build_prompt(row["question"], build_context(selected)))
        items.append({"idx": row.get("idx", idx), "source_dataset": row.get("source_dataset", job["dataset"]),
                      "question": row["question"], "answers": row.get("answers", []),
                      "selected_ranks": [int(x.get("rank", 0)) for x in selected],
                      "selected_scores": [float(x.get("score", 0.0)) for x in selected]})
    return items, prompts


def load_libstdcpp():
    lib = Path(sys.prefix) / "lib" / "libstdc++.so.6"
    if lib.exists():
        os.environ["LD_LIBRARY_PATH"] = f"{lib.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "qa" / "generations")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    jobs = [job for job in json.loads(args.manifest.read_text(encoding="utf-8"))
            if not (args.output_dir / output_name(args.model, job)).exists()]
    if not jobs:
        print("[complete]")
        return
    load_libstdcpp()
    from vllm import LLM, SamplingParams

    name, kwargs = model_source(args.model)
    engine = dict(model=name, dtype=args.dtype, tensor_parallel_size=args.tensor_parallel_size,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  max_model_len=QA["max_input_tokens"] + QA["max_new_tokens"], max_num_seqs=args.max_num_seqs,
                  trust_remote_code=True, **kwargs)
    if args.max_num_batched_tokens is not None:
        engine["max_num_batched_tokens"] = args.max_num_batched_tokens
    llm = LLM(**engine)
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=QA["max_new_tokens"], stop=["\n"])
    tokenizer = llm.get_tokenizer()
    for job in jobs:
        start = time.time()
        items, prompts = prepare(job)
        requests = [{"prompt_token_ids": tokenizer.encode(p, add_special_tokens=True)[-QA["max_input_tokens"]:]} for p in prompts]
        outputs = llm.generate(requests, sampling, use_tqdm=True)
        for item, out in zip(items, outputs):
            item["prediction"] = clean_prediction(out.outputs[0].text if out.outputs else "")
        counts = [len(x["selected_ranks"]) for x in items]
        meta = {"model": args.model, "dataset": job["dataset"], "selector": job["selector_name"], "rule": job["rule"],
                "threshold": float(job.get("threshold", QA["threshold"])), "input_file": str(job["input"]),
                "num_samples": len(items), "avg_selected_docs": sum(counts) / max(1, len(counts)),
                "num_no_context": sum(c == 0 for c in counts), "elapsed_sec": time.time() - start, "backend": "vllm"}
        path = args.output_dir / output_name(args.model, job)
        save_json({"meta": meta, "outputs": items}, path)
        print(f"[saved] {path} avg_ctx={meta['avg_selected_docs']:.3f}")


if __name__ == "__main__":
    main()
