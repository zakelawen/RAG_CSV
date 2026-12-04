import argparse
import ast
import glob
import json
import re
import statistics
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csv_rag.common import ROOT, load_json, save_json


PUNCTUATION = set(string.punctuation)


def normalize_answer(s):
    if s is None:
        return ""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in PUNCTUATION)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match_score(prediction, ground_truth):
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    same = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def metric_max(metric, prediction, answers):
    if not isinstance(answers, list):
        answers = [answers]
    return max((metric(prediction, a) for a in answers), default=0.0)


def parse_collection(s):
    t = s.strip()
    if not t or not ((t[0], t[-1]) in {("[", "]"), ("(", ")"), ("{", "}")}):
        return None
    try:
        return json.loads(t)
    except Exception:
        pass
    try:
        return ast.literal_eval(t)
    except Exception:
        return None


def flatten_answers(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [a for v in x for a in flatten_answers(v)]
    if isinstance(x, dict):
        for key in ("text", "answer", "answers", "aliases"):
            if key in x:
                return flatten_answers(x[key])
        return [str(x)]
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        parsed = parse_collection(s)
        return flatten_answers(parsed) if parsed is not None else [s]
    return [str(x)]


def get_answers(item):
    out, seen = [], set()
    for a in flatten_answers(item.get("answers", [])):
        a = "" if a is None else str(a).strip()
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def get_prediction(item):
    if "prediction" in item:
        return "" if item["prediction"] is None else str(item["prediction"])
    gen = item.get("generation", {})
    pred = gen.get("prediction", "") if isinstance(gen, dict) else ""
    return "" if pred is None else str(pred)


def evaluate_file(path):
    payload = load_json(path)
    meta = payload.get("meta", {})
    em, f1 = [], []
    for item in payload["outputs"]:
        pred, answers = get_prediction(item), get_answers(item)
        em.append(metric_max(exact_match_score, pred, answers))
        f1.append(metric_max(f1_score, pred, answers))
    return {"file": str(path), "model": meta.get("model"), "dataset": meta.get("dataset"), "selector": meta.get("selector"),
            "threshold": meta.get("threshold"), "n": len(em), "em": 100 * sum(em) / len(em), "f1": 100 * sum(f1) / len(f1),
            "ctx": meta.get("avg_selected_docs")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--glob", default=str(ROOT / "results" / "qa" / "generations" / "*.json"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "qa" / "summary.json")
    args = parser.parse_args()
    rows = [evaluate_file(Path(p)) for p in sorted(glob.glob(args.glob))]
    groups = defaultdict(list)
    for row in rows:
        selector = re.sub(r"_seed\d+$", "", str(row["selector"]))
        groups[(row["model"], row["dataset"], selector, row["threshold"])].append(row)
    summary = []
    for (model, dataset, selector, threshold), group in sorted(groups.items(), key=lambda x: tuple(map(str, x[0]))):
        entry = {"model": model, "dataset": dataset, "selector": selector, "threshold": threshold, "runs": len(group)}
        for key in ("em", "f1", "ctx"):
            values = [g[key] for g in group if g[key] is not None]
            if values:
                entry[key] = statistics.mean(values)
                entry[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary.append(entry)
    save_json({"files": rows, "summary": summary}, args.output)
    tau = defaultdict(list)
    for e in summary:
        if str(e["selector"]).startswith("csv_") and "em" in e:
            tau[f"{e['model']}/{e['dataset']}"].append({"tau": e["threshold"], "em": e["em"], "f1": e["f1"]})
    tau = {k: sorted(v, key=lambda x: x["tau"]) for k, v in tau.items() if len(v) > 1}
    if tau:
        save_json(tau, args.output.parent / "tau_study.json")
    print("| Model | Dataset | Selector | tau | Runs | EM | F1 | Ctx |")
    print("|---|---|---|---|---|---|---|---|")
    for e in summary:
        print(f"| {e['model']} | {e['dataset']} | {e['selector']} | {e['threshold']} | {e['runs']} | "
              f"{e.get('em', 0):.2f} ± {e.get('em_std', 0):.2f} | {e.get('f1', 0):.2f} ± {e.get('f1_std', 0):.2f} | "
              f"{e.get('ctx') or 0:.2f} |")


if __name__ == "__main__":
    main()
