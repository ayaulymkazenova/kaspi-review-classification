"""Summary of the log: mean and standard deviation over 3 seeds + loss curves.

Run: python src/summarize.py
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
    # configuration = run_id without the seed
    ok["config"] = ok["run_id"].str.replace(r"_s\d+$", "", regex=True)
    # keep the last run of each run_id (if something was rerun)
    ok = ok.drop_duplicates(subset="run_id", keep="last")

    agg = ok.groupby("config").agg(
        n_seeds=("seed", "nunique"),
        val_f1_mean=("val_macro_f1", "mean"), val_f1_std=("val_macro_f1", "std"),
        test_f1_mean=("test_macro_f1", "mean"), test_f1_std=("test_macro_f1", "std"),
        test_acc_mean=("test_accuracy", "mean"), test_acc_std=("test_accuracy", "std"),
    ).round(4)
    print(agg.to_string())
    agg.to_csv(os.path.join(RESULTS, "summary.csv"))

    # loss curves: one figure per configuration, all seeds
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
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(config)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "plots", f"loss_{config}.png"), dpi=150)
        plt.close(fig)
    print("Plots: results/plots/")


if __name__ == "__main__":
    main()
