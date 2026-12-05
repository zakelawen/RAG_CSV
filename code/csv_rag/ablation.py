import argparse
import gc
import statistics

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import normalize

from .common import CONFIG, MODELS, RESULTS, load_json, run_dir, save_json
from .data import load_splits
from .model import collate, load_scorer, representations
from .train import tokenize


@torch.no_grad()
def extract(lm, prompts, cls_layer, pad_id, batch_size):
    device = next(lm.parameters()).device
    reps = []
    for start in range(0, len(prompts), batch_size):
        ids, mask = collate(prompts[start:start + batch_size], pad_id)
        reps.append(representations(lm, ids.to(device), mask.to(device), cls_layer).cpu().float())
    return torch.cat(reps).numpy()


def fit_lr(train_x, train_y, test_x, test_y):
    cfg = CONFIG["ablation"]
    pca = PCA(n_components=min(cfg["pca_dim"], train_x.shape[1], train_x.shape[0]))
    train_x = normalize(pca.fit_transform(train_x), norm="l2")
    test_x = normalize(pca.transform(test_x), norm="l2")
    clf = LogisticRegression(max_iter=cfg["max_iter"], solver="lbfgs", C=cfg["lr_c"]).fit(train_x, train_y)
    return {"auroc": float(roc_auc_score(test_y, clf.predict_proba(test_x)[:, 1])),
            "accuracy": float(accuracy_score(test_y, clf.predict(test_x)))}


def run(model, seed, batch_size):
    lm, tokenizer, ckpt = load_scorer(model, run_dir("natural", model) / "seeds" / f"seed{seed}.pt")
    splits = load_splits("natural", seed, CONFIG["validation_ratio"])
    train_prompts, train_y = tokenize(tokenizer, splits["train"])
    test_prompts, test_y = tokenize(tokenizer, splits["test"])
    cls_layer = int(ckpt["cls_layer"])
    train_x = extract(lm, train_prompts, cls_layer, tokenizer.pad_token_id, batch_size)
    test_x = extract(lm, test_prompts, cls_layer, tokenizer.pad_token_id, batch_size)
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    return fit_lr(train_x, np.asarray(train_y), test_x, np.asarray(test_y))


def summarize(values):
    return {"mean": 100 * statistics.mean(values), "std": 100 * statistics.stdev(values) if len(values) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["qwen3_4b", "gemma9b"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    out_path = RESULTS / "csv" / "ablation.json"
    out = load_json(out_path) if out_path.exists() else {}
    lines = ["| Model | Setting | AUROC | Acc. |", "|---|---|---|---|"]
    for model in args.models:
        per_seed = out.setdefault(model, {}).setdefault("csv_lr", {})
        for seed in CONFIG["seeds"]:
            if str(seed) not in per_seed:
                per_seed[str(seed)] = run(model, seed, args.batch_size)
                save_json(out, out_path)
        proto = [load_json(run_dir("natural", model) / "seeds" / f"seed{s}.json")["test"]["all"] for s in CONFIG["seeds"]]
        rows = {"CSV+LR": [per_seed[str(s)] for s in CONFIG["seeds"]], "CSV+Proto.": proto}
        out[model]["summary"] = {}
        for name, results in rows.items():
            auroc, acc = summarize([r["auroc"] for r in results]), summarize([r["accuracy"] for r in results])
            out[model]["summary"][name] = {"auroc": auroc, "accuracy": acc}
            cell = (lambda s: f"{s['mean']:.2f}") if len(results) == 1 else (lambda s: f"{s['mean']:.2f} ± {s['std']:.2f}")
            lines.append(f"| {model} | {name} | {cell(auroc)} | {cell(acc)} |")
    save_json(out, out_path)
    (RESULTS / "csv" / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
