import random

from .common import DATA, load_json

LABEL_NAMES = {"relevant": 1, "distracting": 0}


def doc_text(doc):
    if isinstance(doc, dict):
        title = str(doc.get("title", "")).strip()
        text = str(doc.get("text", "")).strip()
        return f"Title: {title}\nText: {text}" if title else text
    return str(doc).strip()


def build_prompt(question, doc):
    return f"Document: {doc_text(doc)}\n\nQuestion: {question}\nAnswer:"


def label_of(item):
    if "label" in item:
        return int(item["label"])
    return LABEL_NAMES[str(item.get("label_name", "")).lower().strip()]


def source_of(item):
    return str(item.get("source_dataset", "unknown")).lower().strip()


def to_examples(setting, items):
    examples = []
    for item in items:
        if setting == "controlled":
            examples.append((item["question"], item["relevant_doc"], 1, source_of(item)))
            examples.append((item["question"], item["distracting_doc"], 0, source_of(item)))
        else:
            examples.append((item["question"], item["doc"], label_of(item), source_of(item)))
    return examples


def strata_key(setting, item):
    if setting == "controlled":
        return (item["source_dataset"],)
    return (item["source_dataset"], label_of(item))


def split_train(setting, items, seed, ratio):
    rng = random.Random(seed)
    strata = {}
    for item in items:
        strata.setdefault(strata_key(setting, item), []).append(item)
    train, val = [], []
    for key in sorted(strata):
        group = strata[key][:]
        rng.shuffle(group)
        n_val = round(len(group) * ratio)
        val += group[:n_val]
        train += group[n_val:]
    assert not {x["question"] for x in train} & {x["question"] for x in val}
    return train, val


def load_splits(setting, seed, ratio):
    train, val = split_train(setting, load_json(DATA / setting / "train.json"), seed, ratio)
    test = load_json(DATA / setting / "eval.json")
    splits = {"train": train, "val": val, "test": test}
    for source in sorted({source_of(x) for x in test}):
        splits[f"test_{source}"] = [x for x in test if source_of(x) == source]
    return {name: to_examples(setting, items) for name, items in splits.items()}
