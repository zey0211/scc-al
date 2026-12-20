"""Figure: what the raw Toulouse data looks like, as a table of a few labelled pixels.

Each row is one pixel: where it is (tile, row, column), its class, and its reflectance at a few
wavelengths (every pixel has 310 bands in total). Runs on your computer with the C1 pixel files.
Saves results/fig/raw_pixels_table.png and .csv.

Usage:  python scripts/fig_raw_table.py --root data/toulouse
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet  # noqa: E402

# one clear example per material type: orange tile, dark asphalt, healthy grass, tree, water, wheat
CLASSES = [1, 8, 19, 21, 29, 31]
WAVELENGTHS = [450, 550, 650, 750, 800, 1000, 1600, 2200]   # blue ... short-wave infrared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=1, help="pixels per class (rows = 6 x this)")
    ap.add_argument("--wavelengths", type=int, nargs="+", default=WAVELENGTHS)
    ap.add_argument("--fontsize", type=float, default=12)
    ap.add_argument("--full-csv", action="store_true",
                    help="also save every band of the picked pixels (one column per band) to raw_pixels_all_bands.csv")
    ap.add_argument("--out", default="results/fig")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = TlseHypDataSet(a.root, pred_mode="pixel", patch_size=1)
    labels = np.asarray(ds.h5py_labels[()]).reshape(len(ds.samples), -1)[:, 0].astype(int)
    names = ds.land_cover_nomenclature
    wv = ds.wv_[ds.bbl_].astype(float)
    wv = wv * 1000 if wv.max() < 10 else wv
    cols = [int(np.argmin(abs(wv - w))) for w in a.wavelengths]
    rng = np.random.default_rng(a.seed)
    pick = []
    for c in CLASSES:
        cand = np.where(labels == c)[0]
        if len(cand):
            pick += rng.choice(cand, min(a.per_class, len(cand)), replace=False).tolist()
    order = np.argsort(pick)                              # h5py reads need increasing indices
    spec = np.asarray(ds.h5py_data[np.array(pick)[order]], dtype=float).reshape(len(pick), -1)
    spec = spec[np.argsort(order)]

    rows = []
    for k, (i, s) in enumerate(zip(pick, spec), 1):
        img, col, row = int(ds.samples[i, 0]), int(ds.samples[i, 2]), int(ds.samples[i, 3])
        m = re.search(r"TLS_(\w+?)_", ds.images_path[img])
        r = {"pixel": k, "tile": m.group(1) if m else img, "row": row, "col": col,
             "class": f"{labels[i]} {names[labels[i]]}"}
        for w, j in zip(a.wavelengths, cols):
            r[f"{wv[j]:.0f} nm"] = f"{float(s[j]):.3f}"
        rows.append(r)
    t = pd.DataFrame(rows)
    t["…"] = f"… {spec.shape[1]} bands"
    t.to_csv(os.path.join(a.out, "raw_pixels_table.csv"), index=False)
    if a.full_csv:                                        # for your own exploration (e.g. in Excel)
        full = t[["pixel", "tile", "row", "col", "class"]].copy()
        bands = pd.DataFrame(np.round(spec, 4), columns=[f"{w:.1f} nm" for w in wv])
        full = pd.concat([full, bands], axis=1)
        full.to_csv(os.path.join(a.out, "raw_pixels_all_bands.csv"), index=False)
        print(f"saved {a.out}/raw_pixels_all_bands.csv ({full.shape[0]} pixels x {spec.shape[1]} bands)")
    print(t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(16, 0.45 * len(t) + 0.8))
    ax.axis("off")
    tab = ax.table(cellText=t.values, colLabels=list(t.columns), loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(a.fontsize)
    tab.scale(1, 1.8)
    for (r, c), cell in tab.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e8eef6")
        if c == list(t.columns).index("class") and r > 0:
            cell.get_text().set_ha("left")
            cell._loc = "left"
    tab.auto_set_column_width(list(range(len(t.columns))))
    ax.set_title(f"Raw Toulouse data: one row per labelled pixel, reflectance (0–1) at {len(a.wavelengths)} of "
                 f"{spec.shape[1]} bands", fontsize=a.fontsize + 2, pad=8)
    fig.text(0.5, 0.02, f"{len(labels):,} pixels in the files, {int(((labels >= 1) & (labels <= 32)).sum()):,} "
             f"labelled, 32 classes · Toulouse Hyperspectral Data Set (AisaFENIX, 1 m)", ha="center",
             fontsize=a.fontsize - 1, color="0.35")
    fig.tight_layout()
    out = os.path.join(a.out, "raw_pixels_table.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
