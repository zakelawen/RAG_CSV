import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
RESULTS = ROOT / "results"
CONFIG = json.loads((ROOT / "config" / "experiments.json").read_text(encoding="utf-8"))
REGISTRY = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))["target_llms"]
PATH_ENV = {"gemma2b": "GEMMA_MODEL_PATH", "qwen3_4b": "QWEN3_4B_MODEL_PATH", "gemma9b": "GEMMA9B_MODEL_PATH"}
MODELS = tuple(CONFIG["models"])
SETTINGS = ("natural", "controlled")


def model_source(model):
    local = os.environ.get(PATH_ENV[model])
    if local:
        return local, {}
    entry = REGISTRY[model]
    return entry["model_id"], {"revision": entry["revision"]}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(setting, model):
    return RESULTS / "csv" / setting / model


def config_name(inject_layer, cls_layer, strength=None):
    name = f"k{inject_layer}_c{cls_layer}"
    if strength is not None and float(strength) != CONFIG["csv"]["steering_strength"]:
        name += f"_lam{str(float(strength)).replace('.', 'p')}"
    return name
