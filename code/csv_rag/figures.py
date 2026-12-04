import argparse
import gc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .ablation import extract
from .common import CONFIG, RESULTS, load_json, run_dir, save_json
from .data import load_splits
from .model import load_model, load_scorer, load_tokenizer, prototype_logits
from .train import tokenize

NAMES = {"gemma2b": "Gemma2-2B", "qwen3_4b": "Qwen3-4B", "gemma9b": "Gemma2-9B"}
OUT = RESULTS / "figures"


def prototype_scores(reps, prototypes, temperature):
    logits = prototype_logits(torch.from_numpy(reps), prototypes, temperature)
    return torch.softmax(logits, dim=-1)[:, 1].numpy()


def separability(models, pca_model, batch_size):
    data = {}
    for model in models:
        checkpoint = run_dir("natural", model) / "seeds" / f"seed{CONFIG['seed']}.pt"
        splits = load_splits("natural", CONFIG["seed"], CONFIG["validation_ratio"])
        sources = [s for _, _, _, s in splits["test"]]
        tokenizer = load_tokenizer(model)
        prompts, labels = tokenize(tokenizer, splits["test"])
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cls_layer = int(ckpt["cls_layer"])
        lm = load_model(model)
        raw = extract(lm, prompts, cls_layer, tokenizer.pad_token_id, batch_size)
        del lm
        gc.collect()
        torch.cuda.empty_cache()
        lm, _, _ = load_scorer(model, checkpoint)
        steered = extract(lm, prompts, cls_layer, tokenizer.pad_token_id, batch_size)
        del lm
        gc.collect()
        torch.cuda.empty_cache()
        entry = {"labels": labels, "sources": sources, "auroc": {}}
        for name, reps in (("original", raw), ("csv", steered)):
            scores = prototype_scores(reps, ckpt["prototypes"], float(ckpt["temperature"]))
            for source in sorted(set(sources)):
                idx = [i for i, s in enumerate(sources) if s == source]
                entry["auroc"][f"{source}/{name}"] = float(roc_auc_score([labels[i] for i in idx], scores[idx]))
            if model == pca_model:
                feats = reps / np.linalg.norm(reps, axis=1, keepdims=True)
                pca = PCA(n_components=2, svd_solver="randomized", random_state=CONFIG["seed"])
                entry[f"pca_{name}"] = pca.fit_transform(feats).tolist()
        data[model] = entry
    save_json(data, OUT / "separability.json")
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    pca_entry = data[pca_model]
    colors = np.where(np.asarray(pca_entry["labels"]) == 1, "#0072B2", "#D55E00")
    for ax, name, title in ((axes[0], "original", "Original"), (axes[1], "csv", "Original + CSV")):
        points = np.asarray(pca_entry[f"pca_{name}"])
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=3, alpha=0.6, linewidths=0)
        ax.set_title(f"{title} ({NAMES[pca_model]})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    for ax, source, title in ((axes[2], "nq", "NQ"), (axes[3], "triviaqa", "TriviaQA")):
        x = np.arange(len(models))
        ax.bar(x - 0.18, [data[m]["auroc"][f"{source}/original"] for m in models], 0.36, label="Original", color="#BBBBBB")
        ax.bar(x + 0.18, [data[m]["auroc"][f"{source}/csv"] for m in models], 0.36, label="Original + CSV", color="#0072B2")
        ax.set_xticks(x, [NAMES[m] for m in models])
        ax.set_ylim(0.5, 1.0)
        ax.set_title(title)
        ax.set_ylabel("AUROC")
    axes[3].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "separability.pdf")
    fig.savefig(OUT / "separability.png", dpi=200)


def studies(models):
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    for model in models:
        selection = load_json(run_dir("natural", model) / "selection.json")
        k, c = selection["inject_layer"], selection["cls_layer"]
        rows = selection["candidates"]
        c_rows = sorted((r["cls_layer"], r["test_auroc"]) for r in rows if r["inject_layer"] == k and r["cls_layer"] != -1)
        k_rows = sorted((r["inject_layer"], r["test_auroc"]) for r in rows if r["cls_layer"] == c)
        lam = load_json(run_dir("natural", model) / "lambda" / "lambda_study.json")["rows"]
        axes[0].plot(*zip(*c_rows), marker="o", label=NAMES[model])
        axes[1].plot(*zip(*k_rows), marker="o", label=NAMES[model])
        axes[2].plot([r["strength"] for r in lam], [r["test_auroc"] for r in lam], marker="o", label=NAMES[model])
    tau_path = RESULTS / "qa" / "tau_study.json"
    if tau_path.exists():
        for key, values in load_json(tau_path).items():
            axes[3].plot([v["tau"] for v in values], [v["em"] for v in values], marker="o", label=key)
    axes[2].set_xscale("log")
    for ax, label in zip(axes, ("Classification layer c", "Injection layer k", r"Strength $\lambda$", r"Threshold $\tau$")):
        ax.set_xlabel(label)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("AUROC")
    axes[3].set_ylabel("EM")
    fig.tight_layout()
    fig.savefig(OUT / "studies.pdf")
    fig.savefig(OUT / "studies.png", dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=["separability", "studies"])
    parser.add_argument("--models", nargs="+", default=["gemma2b", "qwen3_4b"])
    parser.add_argument("--pca-model", default="qwen3_4b")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.figure == "separability":
        separability(args.models, args.pca_model, args.batch_size)
    else:
        studies(args.models)


if __name__ == "__main__":
    main()
