import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm
from transformers import (
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT.parent / "data" / "controlled" / "train.json"
EVAL_PATH = PROJECT_ROOT.parent / "data" / "controlled" / "eval.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "probe"

Q_ENCODER = os.environ.get(
    "DPR_Q_ENCODER",
    "facebook/dpr-question_encoder-single-nq-base",
)
C_ENCODER = os.environ.get(
    "DPR_C_ENCODER",
    "facebook/dpr-ctx_encoder-single-nq-base",
)


def extract_doc_text(doc) -> str:
    if isinstance(doc, dict):
        title = str(doc.get("title", "")).strip()
        text = str(doc.get("text", "")).strip()
        assert text, f"Document dict has empty 'text' field: {doc.keys()}"

        if title:
            return f"Title: {title}\nText: {text}"
        return text

    return str(doc).strip()


def get_source_dataset(sample: dict) -> str:
    for key in ["source_dataset", "dataset_source", "source", "dataset"]:
        if key in sample:
            return str(sample[key]).lower().strip()

    return "unknown"


@torch.no_grad()
def embed_texts(texts, tokenizer, encoder, max_length, batch_size, device, desc):
    out = []

    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = tokenizer(
            texts[i: i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        emb = encoder(**batch).pooler_output
        out.append(emb.cpu())

    return torch.cat(out, dim=0)


def paired_metrics(rel_scores: np.ndarray,
                   dis_scores: np.ndarray,
                   sources_per_pair: np.ndarray) -> dict:
    out = {}

    unique_sources = sorted(set(sources_per_pair.tolist()))
    for subset in unique_sources:
        mask = sources_per_pair == subset
        if not mask.any():
            continue

        rel = rel_scores[mask]
        dis = dis_scores[mask]
        margin = rel - dis

        out[subset] = {
            "paired_acc_rel_gt_dis": float((rel > dis).mean()),
            "paired_tie_rate": float((rel == dis).mean()),
            "paired_margin_mean_rel_minus_dis": float(margin.mean()),
            "paired_margin_median_rel_minus_dis": float(np.median(margin)),
            "rel_score_mean": float(rel.mean()),
            "dis_score_mean": float(dis.mean()),
            "n_pairs": int(mask.sum()),
        }

    margin = rel_scores - dis_scores
    out["combined"] = {
        "paired_acc_rel_gt_dis": float((rel_scores > dis_scores).mean()),
        "paired_tie_rate": float((rel_scores == dis_scores).mean()),
        "paired_margin_mean_rel_minus_dis": float(margin.mean()),
        "paired_margin_median_rel_minus_dis": float(np.median(margin)),
        "rel_score_mean": float(rel_scores.mean()),
        "dis_score_mean": float(dis_scores.mean()),
        "n_pairs": int(len(rel_scores)),
    }

    return out


def process_split(split_path: Path,
                  q_tok,
                  q_enc,
                  c_tok,
                  c_enc,
                  q_max_len,
                  c_max_len,
                  batch_size,
                  device,
                  score_source):
    with open(split_path, "r") as f:
        samples = json.load(f)

    questions = [s["question"] for s in samples]
    rel_docs = [extract_doc_text(s["relevant_doc"]) for s in samples]
    dis_docs = [extract_doc_text(s["distracting_doc"]) for s in samples]
    sources_per_pair = np.array([get_source_dataset(s) for s in samples])

    print(f"  Encoding {len(samples)} questions ({split_path.name}) …")
    q_emb = embed_texts(
        questions,
        q_tok,
        q_enc,
        q_max_len,
        batch_size,
        device,
        desc="    questions",
    )

    print(f"  Encoding {len(samples)} relevant docs …")
    rel_emb = embed_texts(
        rel_docs,
        c_tok,
        c_enc,
        c_max_len,
        batch_size,
        device,
        desc="    relevant docs",
    )

    print(f"  Encoding {len(samples)} distracting docs …")
    dis_emb = embed_texts(
        dis_docs,
        c_tok,
        c_enc,
        c_max_len,
        batch_size,
        device,
        desc="    distract docs",
    )

    if score_source == "dot":
        rel_scores = (q_emb * rel_emb).sum(dim=1).numpy()
        dis_scores = (q_emb * dis_emb).sum(dim=1).numpy()
    elif score_source == "cosine":
        q_n = F.normalize(q_emb, dim=1)
        rel_n = F.normalize(rel_emb, dim=1)
        dis_n = F.normalize(dis_emb, dim=1)
        rel_scores = (q_n * rel_n).sum(dim=1).numpy()
        dis_scores = (q_n * dis_n).sum(dim=1).numpy()
    else:
        raise ValueError(f"Unknown score_source: {score_source}")

    scores = np.concatenate([rel_scores, dis_scores])
    labels = np.concatenate([
        np.ones(len(samples), dtype=np.int64),
        np.zeros(len(samples), dtype=np.int64),
    ])
    sources_flat = np.concatenate([sources_per_pair, sources_per_pair])

    print("  Score diagnostics:")
    print(f"    score source: {score_source}")
    print(f"    rel score mean: {rel_scores.mean():.4f}")
    print(f"    dis score mean: {dis_scores.mean():.4f}")
    print(f"    paired acc rel>dis: {(rel_scores > dis_scores).mean():.4f}")
    print(f"    paired margin rel-dis: {(rel_scores - dis_scores).mean():.4f}")

    return scores, labels, sources_flat, rel_scores, dis_scores, sources_per_pair


def find_best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    s_sorted = scores[order]
    y_sorted = labels[order]

    n = len(scores)
    n_pos = int(labels.sum())

    cum_pos = np.cumsum(y_sorted == 1)
    cum_neg = np.cumsum(y_sorted == 0)

    best_acc = -1.0
    best_t = float(s_sorted[0]) - 1e-6

    acc_all_pos = n_pos / n
    if acc_all_pos > best_acc:
        best_acc = acc_all_pos
        best_t = float(s_sorted[0]) - 1e-6

    for i in range(n):
        tn = cum_neg[i]
        tp = n_pos - cum_pos[i]
        acc = (tn + tp) / n

        if acc > best_acc:
            best_acc = acc
            if i + 1 < n:
                best_t = float((s_sorted[i] + s_sorted[i + 1]) / 2.0)
            else:
                best_t = float(s_sorted[i]) + 1e-6

    return best_t


def evaluate_flat(scores: np.ndarray,
                  labels: np.ndarray,
                  sources: np.ndarray,
                  threshold: float) -> dict:
    out = {}

    unique_sources = sorted(set(sources.tolist()))

    for subset in unique_sources:
        mask = sources == subset
        if not mask.any():
            continue

        s = scores[mask]
        y = labels[mask]
        pred = (s >= threshold).astype(int)

        out[subset] = {
            "auroc": float(roc_auc_score(y, s)),
            "accuracy": float(accuracy_score(y, pred)),
            "score_mean_label_1": float(s[y == 1].mean()),
            "score_mean_label_0": float(s[y == 0].mean()),
            "n_samples": int(mask.sum()),
        }

    pred = (scores >= threshold).astype(int)
    out["combined"] = {
        "auroc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, pred)),
        "score_mean_label_1": float(scores[labels == 1].mean()),
        "score_mean_label_0": float(scores[labels == 0].mean()),
        "n_samples": int(len(scores)),
    }

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Step 8b: DPR similarity baseline"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="DPR encoder batch size. Default: 32",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda / cuda:0 / cuda:1 / cpu. Default: auto",
    )
    parser.add_argument(
        "--q_max_len",
        type=int,
        default=256,
        help="Question max token length. Default: 256, matching Step2 retrieval.",
    )
    parser.add_argument(
        "--c_max_len",
        type=int,
        default=512,
        help="Context max token length. Default: 512, DPR encoder upper bound",
    )
    parser.add_argument(
        "--score_source",
        type=str,
        default="dot",
        choices=["dot", "cosine"],
        help="dot = raw DPR inner product, closer to FAISS score; cosine = older normalized baseline.",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Question encoder: {Q_ENCODER}")
    print(f"Context encoder:  {C_ENCODER}")
    print(f"Question max length: {args.q_max_len}")
    print(f"Context max length:  {args.c_max_len}")
    print(f"Batch size: {args.batch_size}")
    print(f"Score source: DPR encoder {args.score_source} recomputed for both relevant_doc and distracting_doc")

    print("\nLoading DPR encoders …")
    q_tok = DPRQuestionEncoderTokenizerFast.from_pretrained(Q_ENCODER)
    q_enc = DPRQuestionEncoder.from_pretrained(Q_ENCODER).to(device).eval()

    c_tok = DPRContextEncoderTokenizerFast.from_pretrained(C_ENCODER)
    c_enc = DPRContextEncoder.from_pretrained(C_ENCODER).to(device).eval()

    print(f"\n=== Train ({TRAIN_PATH.name}) ===")
    (
        tr_scores,
        tr_labels,
        tr_src,
        tr_rel_scores,
        tr_dis_scores,
        tr_sources_per_pair,
    ) = process_split(
        TRAIN_PATH,
        q_tok,
        q_enc,
        c_tok,
        c_enc,
        args.q_max_len,
        args.c_max_len,
        args.batch_size,
        device,
        args.score_source,
    )

    print(f"\n=== Eval ({EVAL_PATH.name}) ===")
    (
        ev_scores,
        ev_labels,
        ev_src,
        ev_rel_scores,
        ev_dis_scores,
        ev_sources_per_pair,
    ) = process_split(
        EVAL_PATH,
        q_tok,
        q_enc,
        c_tok,
        c_enc,
        args.q_max_len,
        args.c_max_len,
        args.batch_size,
        device,
        args.score_source,
    )

    print("\n=== Calibrating threshold on train only ===")
    threshold = find_best_threshold(tr_scores, tr_labels)
    print(f"  Best train threshold: {threshold:.6f}")

    print("\n=== Eval flat classification results ===")
    eval_flat = evaluate_flat(ev_scores, ev_labels, ev_src, threshold)
    for subset, m in eval_flat.items():
        print(
            f"  {subset:10s}: "
            f"AUROC={m['auroc']:.4f}  "
            f"Acc={m['accuracy']:.4f}  "
            f"mean_pos={m['score_mean_label_1']:.4f}  "
            f"mean_neg={m['score_mean_label_0']:.4f}  "
            f"N={m['n_samples']}"
        )

    print("\n=== Eval paired results ===")
    eval_paired = paired_metrics(ev_rel_scores, ev_dis_scores, ev_sources_per_pair)
    for subset, m in eval_paired.items():
        print(
            f"  {subset:10s}: "
            f"paired_acc={m['paired_acc_rel_gt_dis']:.4f}  "
            f"margin_mean={m['paired_margin_mean_rel_minus_dis']:.4f}  "
            f"rel_mean={m['rel_score_mean']:.4f}  "
            f"dis_mean={m['dis_score_mean']:.4f}  "
            f"N={m['n_pairs']}"
        )

    print("\n=== Train flat classification results (sanity) ===")
    train_flat = evaluate_flat(tr_scores, tr_labels, tr_src, threshold)
    for subset, m in train_flat.items():
        print(
            f"  {subset:10s}: "
            f"AUROC={m['auroc']:.4f}  "
            f"Acc={m['accuracy']:.4f}  "
            f"mean_pos={m['score_mean_label_1']:.4f}  "
            f"mean_neg={m['score_mean_label_0']:.4f}  "
            f"N={m['n_samples']}"
        )

    print("\n=== Train paired results (sanity) ===")
    train_paired = paired_metrics(tr_rel_scores, tr_dis_scores, tr_sources_per_pair)
    for subset, m in train_paired.items():
        print(
            f"  {subset:10s}: "
            f"paired_acc={m['paired_acc_rel_gt_dis']:.4f}  "
            f"margin_mean={m['paired_margin_mean_rel_minus_dis']:.4f}  "
            f"rel_mean={m['rel_score_mean']:.4f}  "
            f"dis_mean={m['dis_score_mean']:.4f}  "
            f"N={m['n_pairs']}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "dpr_baseline.json"

    payload = {
        "dataset_variant": "gold_distractor",
        "score_source": f"dpr_encoder_{args.score_source}_recomputed",
        "positive_doc": "relevant_doc",
        "negative_doc": "distracting_doc",
        "score_note": (
            "relevant_doc has no stored DPR/FAISS retrieval score, so scores "
            "are recomputed with the DPR question/context encoders for both classes. "
            "Default dot score is closer to the FAISS/DPR retrieval score than cosine."
        ),
        "encoder_q": Q_ENCODER,
        "encoder_c": C_ENCODER,
        "q_max_len": args.q_max_len,
        "c_max_len": args.c_max_len,
        "batch_size": args.batch_size,
        "threshold_selected_on_train": float(threshold),
        "eval": {
            "flat": eval_flat,
            "paired": eval_paired,
        },
        "train_sanity": {
            "flat": train_flat,
            "paired": train_paired,
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
