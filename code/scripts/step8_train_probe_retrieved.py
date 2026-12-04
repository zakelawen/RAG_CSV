import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

from validation_split import validation_mask

warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="invalid value encountered in divide")
warnings.filterwarnings("ignore", message="Stochastic Optimizer:.*")
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HIDDEN_DIR = PROJECT_ROOT.parent / "data" / "hidden_states_retrieved"
RESULTS_DIR = PROJECT_ROOT / "results" / "probe_retrieved"
SETTING = "natural"

MODEL_KEYS = ["gemma2b", "gemma9b", "qwen3_4b"]

CLASSIFIERS = ["lr", "mlp", "centroid", "mass_mean"]

PCA_DIM = 16


def train_probe_single(
    train_hs: np.ndarray,
    train_labels: np.ndarray,
    eval_sets: list[tuple[np.ndarray, np.ndarray]],
    classifier: str = "lr",
    pca_dim: int = PCA_DIM,
) -> list[dict]:
    n_components = min(pca_dim, train_hs.shape[1], train_hs.shape[0])
    pca = PCA(n_components=n_components)
    train_norm = normalize(pca.fit_transform(train_hs), norm="l2")

    if classifier == "lr":
        clf = LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            C=1.0,
        )
        clf.fit(train_norm, train_labels)
    elif classifier == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )
        clf.fit(train_norm, train_labels)
    elif classifier in ("centroid", "mass_mean"):
        if not np.array_equal(np.unique(train_labels), np.array([0, 1])):
            raise ValueError(
                f"{classifier} probe requires both labels, got {np.unique(train_labels)}"
            )
        c0 = train_norm[train_labels == 0].mean(axis=0)
        c1 = train_norm[train_labels == 1].mean(axis=0)
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    results = []
    for eval_hs, eval_labels in eval_sets:
        eval_norm = normalize(pca.transform(eval_hs), norm="l2")
        if classifier == "lr":
            probs = clf.predict_proba(eval_norm)[:, 1]
            preds = clf.predict(eval_norm)
            margin = float(np.abs(clf.decision_function(eval_norm)).mean())
        elif classifier == "mlp":
            probs = clf.predict_proba(eval_norm)[:, 1]
            preds = clf.predict(eval_norm)
            eps = 1e-8
            logit = np.log((probs + eps) / (1.0 - probs + eps))
            margin = float(np.abs(logit).mean())
        elif classifier == "centroid":
            d0 = np.linalg.norm(eval_norm - c0, axis=1)
            d1 = np.linalg.norm(eval_norm - c1, axis=1)
            preds = (d1 < d0).astype(int)
            probs = d0 - d1
            margin = float(np.abs(d0 - d1).mean())
        else:
            probs = eval_norm @ (c1 - c0)
            preds = (probs >= 0.0).astype(int)
            margin = float(np.abs(probs).mean())
        results.append({
            "auroc": float(roc_auc_score(eval_labels, probs)),
            "accuracy": float(accuracy_score(eval_labels, preds)),
            "avg_margin": float(margin),
        })
    return results


def process_model(model_key: str, classifiers_to_run: list[str]):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = HIDDEN_DIR / model_key / "train_hidden_states.pt"
    eval_path = HIDDEN_DIR / model_key / "eval_hidden_states.pt"
    if not train_path.exists() or not eval_path.exists():
        print(f"  [skip] Hidden states not found for {model_key}. Run step6_extract_hidden_states_retrieved.py first.")
        return

    print(f"\nProcessing {model_key} …")

    train_data = torch.load(train_path, map_location="cpu", weights_only=False)
    eval_data = torch.load(eval_path, map_location="cpu", weights_only=False)

    train_hs = train_data["hidden_states"].numpy()
    eval_hs = eval_data["hidden_states"].numpy()

    train_labels = np.array([1 if l == "relevant" else 0 for l in train_data["labels"]])
    eval_labels = np.array([1 if l == "relevant" else 0 for l in eval_data["labels"]])

    train_sources = np.array(train_data["dataset_source"])
    eval_sources = np.array(eval_data["dataset_source"])

    val_mask = validation_mask(SETTING, train_data["questions"])
    fit_mask = ~val_mask

    N_train, L, D = train_hs.shape
    num_transformer_layers = L - 1
    print(f"  Train: {int(fit_mask.sum())}, Validation: {int(val_mask.sum())}, Eval: {eval_hs.shape[0]}, "
          f"Layers: {L} (0=emb, 1..{num_transformer_layers}=transformer)")
    print(f"  Classifiers: {classifiers_to_run}")

    datasets = sorted(set(train_data["dataset_source"]))
    subsets = {ds: {
        "train_mask": fit_mask & (train_sources == ds),
        "val_mask": val_mask & (train_sources == ds),
        "eval_mask": eval_sources == ds,
    } for ds in datasets}
    subsets["combined"] = {
        "train_mask": fit_mask,
        "val_mask": val_mask,
        "eval_mask": np.ones(eval_hs.shape[0], dtype=bool),
    }

    all_results: dict[str, dict] = {clf: {} for clf in classifiers_to_run}

    for layer_idx in range(L):
        layer_key = f"layer_{layer_idx}"
        for clf in classifiers_to_run:
            all_results[clf][layer_key] = {}

        tr_hs_layer = train_hs[:, layer_idx, :]
        ev_hs_layer = eval_hs[:, layer_idx, :]

        for subset_name, masks in subsets.items():
            tr_mask, va_mask, ev_mask = masks["train_mask"], masks["val_mask"], masks["eval_mask"]
            for clf in classifiers_to_run:
                val_metrics, test_metrics = train_probe_single(
                    tr_hs_layer[tr_mask], train_labels[tr_mask],
                    [(tr_hs_layer[va_mask], train_labels[va_mask]),
                     (ev_hs_layer[ev_mask], eval_labels[ev_mask])],
                    classifier=clf,
                )
                test_metrics["val_auroc"] = val_metrics["auroc"]
                test_metrics["val_accuracy"] = val_metrics["accuracy"]
                all_results[clf][layer_key][subset_name] = test_metrics

        line = f"  Layer {layer_idx:2d}:"
        for clf in classifiers_to_run:
            m = all_results[clf][layer_key]["combined"]
            line += f"  {clf}={m['val_auroc']:.4f}/{m['auroc']:.4f}"
        print(line)

    selection = {}
    for clf in classifiers_to_run:
        results_path = RESULTS_DIR / f"{model_key}_probe_results_{clf}.json"
        with open(results_path, "w") as f:
            json.dump(all_results[clf], f, indent=2)
        print(f"  Saved → {results_path}")
        best_layer = max(all_results[clf], key=lambda k: all_results[clf][k]["combined"]["val_auroc"])
        selection[clf] = {
            "layer": best_layer,
            "criterion": "validation AUROC (combined)",
            "val_auroc": all_results[clf][best_layer]["combined"]["val_auroc"],
            "test": all_results[clf][best_layer],
        }

    selection_path = RESULTS_DIR / f"{model_key}_probe_selection.json"
    with open(selection_path, "w") as f:
        json.dump(selection, f, indent=2)
    print("  Layer selected by validation AUROC (combined) per classifier:")
    for clf, s in selection.items():
        print(f"    {clf:9s}: {s['layer']}  val AUROC={s['val_auroc']:.4f}  test AUROC={s['test']['combined']['auroc']:.4f}")
    print(f"  Saved → {selection_path}")

    fig, ax = plt.subplots(figsize=(12, 5))
    color_map = {
        "lr": "#1f77b4",
        "mlp": "#d62728",
        "centroid": "#2ca02c",
        "mass_mean": "#9467bd",
    }
    for clf in classifiers_to_run:
        aurocs = [all_results[clf][f"layer_{i}"]["combined"]["val_auroc"]
                  for i in range(L)]
        ax.plot(range(L), aurocs, "-", linewidth=1.6,
                color=color_map.get(clf, None),
                label=clf, marker="o", markersize=3)

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, label="chance")
    ax.set_xlabel("Layer Index (0=embedding, 1..N=transformer layers)")
    ax.set_ylabel("Validation AUROC (combined)")
    ax.set_title(f"{model_key} — Retrieved-doc probe validation AUROC by layer (combined subset)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_path = RESULTS_DIR / f"{model_key}_auroc_by_layer.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"  Saved figure → {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Step 8: Train probes on retrieved documents (LR / MLP / Centroid / Mass-Mean)")
    parser.add_argument("--model", type=str, default="all",
                        choices=MODEL_KEYS + ["all"])
    parser.add_argument("--classifier", type=str, default="all",
                        choices=CLASSIFIERS + ["all"],
                        help="Which classifier to run. Default: all classifiers.")
    args = parser.parse_args()

    models = MODEL_KEYS if args.model == "all" else [args.model]
    classifiers_to_run = CLASSIFIERS if args.classifier == "all" else [args.classifier]

    for m in models:
        process_model(m, classifiers_to_run=classifiers_to_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
