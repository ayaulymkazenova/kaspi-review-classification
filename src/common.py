"""Shared helpers: class labels, seeds, metrics, experiment log."""
import csv
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

# Categories. Order matters: index in this list = class id.
# If you change the categories, change them here and in the README (labeling rules).
LABELS = ["quality", "appearance", "size_fit", "wrong_item", "satisfied"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_PATH = os.path.join(ROOT, "data", "test", "test.csv")
TRAIN_PATH = os.path.join(ROOT, "data", "splits", "train.csv")
VAL_PATH = os.path.join(ROOT, "data", "splits", "val.csv")
RESULTS = os.path.join(ROOT, "results")
LOG_PATH = os.path.join(RESULTS, "experiment_log.csv")
for _sub in ["history", "predictions", "plots"]:          # result folders are created automatically
    os.makedirs(os.path.join(RESULTS, _sub), exist_ok=True)

KAZAKH_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def set_seed(seed):
    """Fix every source of randomness so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_text(text):
    """Normalization for duplicate search: lower case, no punctuation, single spaces."""
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def guess_lang(text):
    """Rough language guess from letters. In the test set the language is labeled BY HAND."""
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return "ru"
    kz_share = sum(c in KAZAKH_LETTERS for c in letters) / len(letters)
    if kz_share > 0.04:
        return "kk"
    return "ru"


def load_split(path):
    df = pd.read_csv(path)
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"{path}: unknown labels {unknown}. Allowed: {LABELS}")
    df["y"] = df["label"].map(LABEL2ID)
    return df


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        # macro-F1 = mean F1 over classes present in y_true or y_pred (every class has equal weight)
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hardware_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


LOG_FIELDS = [
    "run_id", "timestamp", "model", "seed", "max_len", "freeze", "lr", "epochs", "best_epoch",
    "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
    "train_time_s", "hardware", "status", "command", "notes",
]


def log_run(row):
    """Append a row to results/experiment_log.csv. ALL runs are logged, including failed ones."""
    os.makedirs(RESULTS, exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    row = {k: row.get(k, "") for k in LOG_FIELDS}
    row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_predictions(df, preds, probs, path):
    """Save predictions so that every metric can be recomputed without the model."""
    out = df[["id", "text", "label"]].copy()
    if "lang" in df.columns:
        out["lang"] = df["lang"]
    out["pred"] = [LABELS[p] for p in preds]
    out["confidence"] = np.max(probs, axis=1).round(4)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
