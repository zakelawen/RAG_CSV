from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT.parent / "data"
DPR_DIR = DATA_DIR / "dpr_download"

DPR_NQ_TRAIN = DPR_DIR / "nq-train.json"
DPR_TRIVIA_TRAIN = DPR_DIR / "trivia-train.json"
DPR_NQ_TEST = DPR_DIR / "nq-test.csv"
DPR_TRIVIA_TEST = DPR_DIR / "trivia-test.csv"

QUERIES_DIR = DATA_DIR / "queries"
RETRIEVED_DIR = DATA_DIR / "retrieved"
ANNOTATED_DIR = DATA_DIR / "annotated"
FINAL_DIR = DATA_DIR / "controlled"

GPT_API_URL = os.environ.get("ANNOTATION_API_URL", os.environ.get("GPT_API_URL", ""))
GPT_API_KEY = os.environ.get("ANNOTATION_API_KEY", os.environ.get("GPT_API_KEY", ""))
GPT_MODEL = os.environ.get("ANNOTATION_MODEL", "gpt-5.4")

QUERIES_PER_DATASET = 6000
DATASETS = ["nq", "triviaqa"]
TRAIN_RATIO = 0.8
SEED = 42
CONFIDENCE_THRESHOLD = None

DPR_QUESTION_ENCODER = "facebook/dpr-question_encoder-single-nq-base"
RETRIEVAL_TOP_K = 1

TARGET_LLMS = {
    "gemma2b": os.environ.get("GEMMA_MODEL_PATH", "google/gemma-2-2b"),
    "qwen3_4b": os.environ.get("QWEN3_4B_MODEL_PATH", "Qwen/Qwen3-4B-Base"),
    "gemma9b": os.environ.get("GEMMA9B_MODEL_PATH", "google/gemma-2-9b"),
}
TARGET_LLM = TARGET_LLMS["gemma2b"]
