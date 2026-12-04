import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from csv_rag.common import CONFIG, DATA, load_json
from csv_rag.data import split_train

SETTING_NAMES = {"gold": "controlled", "controlled": "controlled", "retrieved": "natural", "natural": "natural"}


def validation_questions(setting):
    setting = SETTING_NAMES[setting]
    _, val = split_train(setting, load_json(DATA / setting / "train.json"), CONFIG["seed"], CONFIG["validation_ratio"])
    return {item["question"] for item in val}


def validation_mask(setting, questions):
    held = validation_questions(setting)
    mask = np.array([q in held for q in questions], dtype=bool)
    if not mask.any() or mask.all():
        raise ValueError("validation split does not match the training questions")
    return mask
