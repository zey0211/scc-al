"""Paper figure: test macro-F1 against the number of labels, mean over 3 splits x 3 seeds,
for the from-scratch and SpectralEarth-initialised ViT-S. Line style and marker differ per
method, so the figure also reads in black and white.

Usage:  python scripts/fig_c7_curves.py            (reads results/c5_low and results/c7)
Output: paper/Figures/PDF/fig_curves.pdf and paper/Figures/PNG/fig_curves.png (the IGARSS template's folders)
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FULL = {"scratch": 0.691, "pretrained": 0.664}        # C4: all pool labels, mean of splits 2-4
STYLE = {  # label, colour, line style, marker, line width, order
    "scc":       ("SCC (ours)", "#257de0", "-",  "o", 2.0, 5),
    "badge":     ("BADGE",      "#f47230", "--", "s", 2.0, 4),
    "random":    ("Random",     "#191919", ":",  "^", 1.6, 3),
    "entropy":   ("Entropy",    "#8a8a8a", "-.", "x", 1.0, 2),
    "probcover": ("ProbCover",  "#8a8a8a", (0, (5, 1, 1, 1, 1, 1)), "+", 1.0, 2),
}
TITLE = {"scratch": "(a) from scratch", "pretrained": "(b) SpectralEarth initialisation"}


def main():
    files = glob.glob("results/c5_low/*seed?.csv") + glob.glob("results/c7/*seed?.csv")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    for ax, init in zip(axes, ["scratch", "pretrained"]):
        for m, (lab, col, ls, mk, lw, z) in STYLE.items():
            s = d[(d["init"] == init) & (d["method"] == m)].groupby("n_labels")["macro_f1"].agg(["mean", "std"])
            ax.plot(s.index, s["mean"], color=col, ls=ls, lw=lw, marker=mk, ms=3.5, zorder=z, label=lab)
            if m in ("scc", "badge"):
                ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=col, alpha=0.12, lw=0)
        ax.axhline(FULL[init], color="#191919", lw=0.6, ls=(0, (1, 3)))
        ax.text(508, FULL[init] + 0.004, "all pool labels", ha="right", va="bottom", fontsize=7, color="#444444")
        ax.set_title(TITLE[init], fontsize=8.5)
        ax.set_xlabel("labelled pixels")
        ax.set_xticks([32, 128, 256, 384, 512])
        ax.set_xlim(20, 524)
        ax.set_ylim(0.38, 0.72)
        ax.grid(color="#dddddd", lw=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("test macro-F1")
    axes[1].legend(loc="lower right", fontsize=7, frameon=False, ncol=2, handlelength=3.2)
    fig.tight_layout(pad=0.4)
    for sub in ("PDF", "PNG"):
        os.makedirs(f"paper/Figures/{sub}", exist_ok=True)
    fig.savefig("paper/Figures/PDF/fig_curves.pdf")
    fig.savefig("paper/Figures/PNG/fig_curves.png", dpi=300)
    print("saved paper/Figures/PDF/fig_curves.pdf and paper/Figures/PNG/fig_curves.png")


if __name__ == "__main__":
    main()
