"""Считает все метрики ТОЛЬКО из сохранённых файлов предсказаний (модель не нужна).

Пример:
  python src/evaluate.py results/predictions/tf_len128_full_s42_test.csv
Выводит accuracy, macro-F1, отчёт по классам, метрики по языкам, рисует матрицу ошибок
и сохраняет все ошибки в results/errors_<имя>.csv (колонку cause заполняете вы сами).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from common import LABELS, RESULTS, compute_metrics

MIN_GROUP = 20  # по заданию: если в языковой группе < 20 отзывов, число не приводим, а разбираем примеры


def evaluate(path):
    df = pd.read_csv(path)
    name = os.path.splitext(os.path.basename(path))[0]
    y, p = df["label"], df["pred"]
    m = compute_metrics(y, p)
    print(f"=== {name} ===  n={len(df)}  accuracy={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}")
    print(classification_report(y, p, labels=LABELS, zero_division=0, digits=3))

    if "lang" in df.columns:
        print("По языкам:")
        for lang, g in df.groupby("lang"):
            if len(g) < MIN_GROUP:
                print(f"  {lang}: n={len(g)} — меньше {MIN_GROUP}, метрику не приводим, разбираем примеры")
            else:
                gm = compute_metrics(g["label"], g["pred"])
                print(f"  {lang}: n={len(g)}  accuracy={gm['accuracy']:.3f}  macro-F1={gm['macro_f1']:.3f}")

    cm = confusion_matrix(y, p, labels=LABELS)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title(f"{name}\nmacro-F1={m['macro_f1']:.3f}")
    fig.tight_layout()
    os.makedirs(os.path.join(RESULTS, "plots"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS, "plots", f"cm_{name}.png"), dpi=150)
    plt.close(fig)

    errors = df[y != p].copy()
    errors["cause"] = ""   # заполните вручную: сленг, смесь языков, несколько проблем в одном отзыве, сарказм...
    errors.to_csv(os.path.join(RESULTS, f"errors_{name}.csv"), index=False)
    print(f"Ошибок: {len(errors)} -> results/errors_{name}.csv")
    return m


if __name__ == "__main__":
    for path in sys.argv[1:]:
        evaluate(path)
