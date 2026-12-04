import argparse
import shutil
import statistics

from .common import CONFIG, MODELS, RESULTS, SETTINGS, config_name, load_json, run_dir, save_json
from .train import train_config


def search(model, setting, checkpointing, shard="0/1"):
    out = run_dir(setting, model) / "search"
    index, count = map(int, shard.split("/"))
    candidates = CONFIG["models"][model]["candidate_layers"][setting]
    path_of = lambda k, c: out / f"{config_name(k, c)}_seed{CONFIG['seed']}.json"
    submitted = CONFIG["models"][model]["submitted_layers"][setting]
    share = candidates[index::count]
    share = sorted(share, key=lambda pair: list(pair) != list(submitted))
    for inject_layer, cls_layer in share:
        if not path_of(inject_layer, cls_layer).exists():
            train_config(model, setting, inject_layer, cls_layer, CONFIG["seed"], out, checkpointing=checkpointing)
    if not all(path_of(k, c).exists() for k, c in candidates):
        print(f"{model} {setting}: shard {shard} done, other shards still running")
        return None
    rows = []
    for inject_layer, cls_layer in candidates:
        result = load_json(path_of(inject_layer, cls_layer))
        rows.append({"inject_layer": inject_layer, "cls_layer": cls_layer, "best_epoch": result["best_epoch"],
                     "val_auroc": result["val"]["auroc"], "test_auroc": result["test"]["all"]["auroc"]})
    best = max(rows, key=lambda r: r["val_auroc"])
    selection = {"model": model, "setting": setting, "seed": CONFIG["seed"], "criterion": "validation AUROC",
                 "inject_layer": best["inject_layer"], "cls_layer": best["cls_layer"], "val_auroc": best["val_auroc"],
                 "candidates": rows}
    save_json(selection, run_dir(setting, model) / "selection.json")
    print(f"{model} {setting}: k={best['inject_layer']} c={best['cls_layer']} val AUROC {best['val_auroc']:.4f}")
    return selection


def seeds(model, setting, checkpointing):
    selection = load_json(run_dir(setting, model) / "selection.json")
    k, c = selection["inject_layer"], selection["cls_layer"]
    out = run_dir(setting, model) / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    name = config_name(k, c)
    for seed in CONFIG["seeds"]:
        target = out / f"seed{seed}.json"
        if target.exists():
            continue
        source = run_dir(setting, model) / "search" / f"{name}_seed{seed}"
        if source.with_suffix(".json").exists():
            shutil.copy2(source.with_suffix(".json"), target)
            shutil.copy2(source.with_suffix(".pt"), out / f"seed{seed}.pt")
            continue
        train_config(model, setting, k, c, seed, out / "tmp", checkpointing=checkpointing)
        for ext in (".json", ".pt"):
            shutil.move(out / "tmp" / f"{name}_seed{seed}{ext}", out / f"seed{seed}{ext}")
    shutil.rmtree(out / "tmp", ignore_errors=True)


def lambda_study(model, checkpointing):
    selection = load_json(run_dir("natural", model) / "selection.json")
    k, c = selection["inject_layer"], selection["cls_layer"]
    out = run_dir("natural", model) / "lambda"
    rows = []
    for strength in CONFIG["lambda_study"]["values"]:
        path = out / f"{config_name(k, c, strength)}_seed{CONFIG['seed']}.json"
        if path.exists():
            result = load_json(path)
        elif float(strength) == CONFIG["csv"]["steering_strength"]:
            result = load_json(run_dir("natural", model) / "seeds" / f"seed{CONFIG['seed']}.json")
        else:
            result = train_config(model, "natural", k, c, CONFIG["seed"], out, strength=strength,
                                  checkpointing=checkpointing)
        rows.append({"strength": strength, "best_epoch": result["best_epoch"], "val_auroc": result["val"]["auroc"],
                     "test_auroc": result["test"]["all"]["auroc"], "test_accuracy": result["test"]["all"]["accuracy"]})
    save_json({"model": model, "inject_layer": k, "cls_layer": c, "rows": rows}, out / "lambda_study.json")


def mean_std(values):
    return {"mean": 100 * statistics.mean(values), "std": 100 * statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": [100 * v for v in values]}


def fmt(stat):
    return f"{stat['mean']:.2f}" if len(stat["values"]) == 1 else f"{stat['mean']:.2f} ± {stat['std']:.2f}"


def report():
    summary, lines = {}, ["| Setting | Model | k | c | Subset | AUROC | Acc. |", "|---|---|---|---|---|---|---|"]
    for setting in SETTINGS:
        for model in MODELS:
            sel_path = run_dir(setting, model) / "selection.json"
            seed_files = [run_dir(setting, model) / "seeds" / f"seed{s}.json" for s in CONFIG["seeds"]]
            if not sel_path.exists() or not all(p.exists() for p in seed_files):
                continue
            selection = load_json(sel_path)
            results = [load_json(p) for p in seed_files]
            entry = {"inject_layer": selection["inject_layer"], "cls_layer": selection["cls_layer"],
                     "best_epochs": [r["best_epoch"] for r in results]}
            for subset in results[0]["test"]:
                auroc = mean_std([r["test"][subset]["auroc"] for r in results])
                acc = mean_std([r["test"][subset]["accuracy"] for r in results])
                entry[subset] = {"auroc": auroc, "accuracy": acc}
                lines.append(f"| {setting} | {model} | {selection['inject_layer']} | {selection['cls_layer']} | {subset} | "
                             f"{fmt(auroc)} | {fmt(acc)} |")
            summary.setdefault(setting, {})[model] = entry
    save_json(summary, RESULTS / "csv" / "summary.json")
    (RESULTS / "csv" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["search", "seeds", "lambda", "report"])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--setting", choices=SETTINGS, default="natural")
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.command == "search":
        search(args.model, args.setting, args.checkpointing, args.shard)
    elif args.command == "seeds":
        seeds(args.model, args.setting, args.checkpointing)
    elif args.command == "lambda":
        lambda_study(args.model, args.checkpointing)
    else:
        report()


if __name__ == "__main__":
    main()
