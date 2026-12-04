import argparse
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "controlled"


def unquote(title):
    title = str(title).strip()
    if len(title) > 1 and title[0] == '"' and title[-1] == '"':
        return title[1:-1].replace('""', '"').strip()
    return title


def normalize(path):
    items = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for item in items:
        for key in ("relevant_doc", "distracting_doc"):
            doc = item.get(key)
            if isinstance(doc, dict) and "title" in doc:
                new = unquote(doc["title"])
                if new != doc["title"]:
                    doc["title"] = new
                    changed += 1
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return len(items), changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    for split in ("train", "eval"):
        n, changed = normalize(args.data_dir / f"{split}.json")
        print(f"{split}: {n} questions, {changed} titles unquoted")


if __name__ == "__main__":
    main()
