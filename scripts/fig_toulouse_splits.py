"""Figure: Toulouse split on the map (pool / validation / test), to show the sets are spatially disjoint.

Runs on your computer; needs only splits/toulouse_split<k>.npz and splits/toulouse_coords.npz.
Usage:  python scripts/fig_toulouse_splits.py --split 2
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=2)
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--max-points", type=int, default=150000, help="per set, for a light figure")
    ap.add_argument("--out", default="results/fig")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sp = np.load(os.path.join(a.splits_dir, f"toulouse_split{a.split}.npz"))
    cz = np.load(os.path.join(a.splits_dir, "toulouse_coords.npz"))
    x0, y0 = cz["x"].min(), cz["y"].min()
    rng = np.random.default_rng(0)
    sets = [("pool", "query pool (labels can be requested)", "#2b6cb0"),
            ("val_full", "validation", "#d69e2e"),
            ("test", "test", "#c53030")]
    fig, ax = plt.subplots(figsize=(7, 8))
    for key, label, colour in sets:
        ind = sp[key]
        if len(ind) > a.max_points:
            ind = rng.choice(ind, a.max_points, replace=False)
        ax.scatter((cz["x"][ind] - x0) / 1000, (cz["y"][ind] - y0) / 1000, s=0.3, c=colour, lw=0,
                   rasterized=True, label=f"{label}: {len(sp[key]):,} px")
    ax.set_aspect("equal")
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.set_title(f"Toulouse, official split {a.split}: spatially disjoint sets")
    leg = ax.legend(loc="lower left", markerscale=25, fontsize=9, frameon=True)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(a.out, f"toulouse_split{a.split}_map.png")
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
