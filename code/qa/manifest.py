import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csv_rag.common import CONFIG, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", nargs="+", default=["nq", "triviaqa"])
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["seeds"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[CONFIG["qa"]["threshold"]])
    parser.add_argument("--scores-dir", default="results/qa/scores")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [{"input": f"{args.scores_dir}/{args.model}_{dataset}_seed{seed}.json", "dataset": dataset,
             "selector_name": f"csv_{args.model}_seed{seed}", "rule": "score_threshold", "threshold": threshold}
            for dataset in args.datasets for seed in args.seeds for threshold in args.thresholds]
    missing = [job["input"] for job in jobs if not (ROOT / job["input"]).exists()]
    if missing:
        raise FileNotFoundError(missing[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(jobs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
