"""Сводка по журналу: среднее и стандартное отклонение по 3 сидам + кривые потерь.

Запуск: python src/summarize.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import LOG_PATH, RESULTS


def main():
    log = pd.read_csv(LOG_PATH)
    ok = log[log["status"] == "ok"].copy()
    # конфигурация = run_id без сида
    ok["config"] = ok["run_id"].str.replace(r"_s\d+$", "", regex=True)
    # последний запуск каждого run_id (если что-то перезапускали)
    ok = ok.drop_duplicates(subset="run_id", keep="last")

    agg = ok.groupby("config").agg(
        n_seeds=("seed", "nunique"),
        val_f1_mean=("val_macro_f1", "mean"), val_f1_std=("val_macro_f1", "std"),
        test_f1_mean=("test_macro_f1", "mean"), test_f1_std=("test_macro_f1", "std"),
        test_acc_mean=("test_accuracy", "mean"), test_acc_std=("test_accuracy", "std"),
    ).round(4)
    print(agg.to_string())
    agg.to_csv(os.path.join(RESULTS, "summary.csv"))

    # кривые потерь: одна картинка на конфигурацию, все сиды
    os.makedirs(os.path.join(RESULTS, "plots"), exist_ok=True)
    for config in agg.index:
        files = sorted(glob.glob(os.path.join(RESULTS, "history", f"{config}_s*.csv")))
        if not files:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, f in enumerate(files):
            h = pd.read_csv(f)
            seed = f.rsplit("_s", 1)[1].replace(".csv", "")
            ax.plot(h["epoch"], h["train_loss"], color=f"C{i}", label=f"train s{seed}")
            ax.plot(h["epoch"], h["val_loss"], color=f"C{i}", linestyle="--", label=f"val s{seed}")
        ax.set_xlabel("эпоха")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(config)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "plots", f"loss_{config}.png"), dpi=150)
        plt.close(fig)
    print("Графики: results/plots/")


if __name__ == "__main__":
    main()
