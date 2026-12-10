"""C5/C7 – summarise active learning runs: mean ± sd over seeds per method and start.

Reads every <tag>.csv in --dir (written by c5_active_learning.py) and prints
  - test macro-F1 at a few label budgets (mean ± sd over seeds)
  - AUC = mean test macro-F1 over all rounds (rewards climbing fast), mean ± sd
and saves summary.csv plus a learning-curve figure (mean line, ±sd band) per start.

Usage:  python scripts/c5_summary.py --dir results/c5_low --split 2
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["random", "entropy", "badge", "probcover"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/c5_low")
    ap.add_argument("--split", type=int, default=None, help="only this split (default: all)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    a = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(a.dir, "*.csv"))) if re.search(r"_seed\d+\.csv$", f)]
    d = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    d["method_name"] = d["file"].str.replace(r"^(enmap_)?split\d+_(pretrained|scratch)_", "", regex=True) \
                                .str.replace(r"_seed\d+\.csv$", "", regex=True)
    if a.split is not None:
        d = d[d["split"] == a.split]
    runs = d.groupby(["method_name", "init", "seed"]).size()
    print(f"{len(files)} files; runs per method/start: "
          f"{runs.groupby(['method_name', 'init']).size().to_dict()}\n")

    auc = d.groupby(["method_name", "init", "seed"])["macro_f1"].mean().groupby(["method_name", "init"])
    rows = []
    for (m, i), g in d.groupby(["method_name", "init"]):
        r = dict(method=m, init=i, seeds=g["seed"].nunique(),
                 auc=auc.mean()[(m, i)], auc_sd=auc.std()[(m, i)])
        for b in a.budgets:
            v = g[g["n_labels"] == b]["macro_f1"]
            r[f"f1@{b}"] = f"{v.mean():.3f}±{v.std():.3f}" if len(v) else "-"
        r["query_s"] = g["query_s"].mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t["o"] = t["method"].map(lambda m: ORDER.index(m) if m in ORDER else len(ORDER))
    t = t.sort_values(["init", "o", "method"]).drop(columns="o")
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format="%.3f"))
    t.to_csv(os.path.join(a.dir, "summary.csv"), index=False)

    inits = sorted(d["init"].unique())
    fig, axes = plt.subplots(1, len(inits), figsize=(6 * len(inits), 4.2), sharey=True, squeeze=False)
    for ax, i in zip(axes[0], inits):
        for m, g in d[d["init"] == i].groupby("method_name"):
            s = g.groupby("n_labels")["macro_f1"].agg(["mean", "std"]).fillna(0)
            ax.plot(s.index, s["mean"], marker="o", ms=3, label=m)
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("labelled pixels")
        ax.set_title(i)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("test macro-F1 (mean ± sd over seeds)")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(a.dir, "learning_curves.png")
    fig.savefig(out, dpi=150)
    print(f"\nsaved {a.dir}/summary.csv and {out}")


if __name__ == "__main__":
    main()
