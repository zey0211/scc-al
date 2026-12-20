"""Figure: EnMAP-NLCD examples for slides. Runs on TRUBA (the data stays there); writes only PNG figures.

Picks --n patches with many classes (different main classes), and draws for each a true-colour
image next to its NLCD label map, plus mean spectra of a few classes. Every figure carries the
required credit line. Usage (inside the container, via slurm/fig_enmap_examples.slurm):
  python scripts/fig_enmap_examples.py --root /arf/scratch/$USER/data/enmap_nlcd/enmap_nlcd
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_sensor_fit import fetch, GITHUB  # noqa: E402

CREDIT = "Contains modified EnMAP data © DLR 2025 (SpectralEarth / EnMAP-NLCD)"
NLCD = {11: ("Open water", "#466b9f"), 12: ("Ice / snow", "#d1def8"), 21: ("Developed, open", "#dec5c5"),
        22: ("Developed, low", "#d99282"), 23: ("Developed, medium", "#eb0000"),
        24: ("Developed, high", "#ab0000"), 31: ("Barren", "#b3ac9f"), 41: ("Deciduous forest", "#68ab5f"),
        42: ("Evergreen forest", "#1c5f2c"), 43: ("Mixed forest", "#b5c58f"), 52: ("Shrub / scrub", "#ccb879"),
        71: ("Grassland", "#dfdfc2"), 81: ("Pasture / hay", "#dcd939"), 82: ("Cultivated crops", "#ab6c28"),
        90: ("Woody wetlands", "#b8d9eb"), 95: ("Herbaceous wetlands", "#6c9fb8")}
NODATA = -32768


def rgb(img, bands):
    out = np.stack([img[b].astype(float) for b in bands], -1)
    out[out == NODATA] = np.nan
    lo, hi = np.nanpercentile(out, 2), np.nanpercentile(out, 98)
    return np.nan_to_num(np.clip((out - lo) / (hi - lo), 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--patches", default="results/c1_enmap/patches.csv")
    ap.add_argument("--cache", default="/arf/scratch/" + os.environ.get("USER", "") + "/data/spectralearth")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default="results/fig")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tab = np.genfromtxt(fetch(GITHUB + "data/enmap_bands_remapped.csv", os.path.join(a.cache, "enmap_bands.csv")),
                        delimiter=",", names=True)
    wl = tab["center_nm"].astype(float)
    bands = [int(np.argmin(abs(wl - w))) for w in (640, 550, 460)]

    p = pd.read_csv(a.patches, dtype={"scene": str, "patch": str})
    p = p.sort_values("n_classes", ascending=False)
    pick, seen = [], set()
    for _, r in p.iterrows():                        # many classes, different main class each
        if r["majority"] not in seen:
            pick.append(r)
            seen.add(r["majority"])
        if len(pick) == a.n:
            break

    codes = sorted(NLCD)
    cmap = ListedColormap([NLCD[c][1] for c in codes])
    norm = BoundaryNorm([c - 0.5 for c in codes] + [codes[-1] + 0.5], cmap.N)
    fig, axes = plt.subplots(len(pick), 2, figsize=(7.5, 3.6 * len(pick)), squeeze=False)
    present, spectra = set(), {}
    for row, r in zip(axes, pick):
        folder, scene = r["scene"], r["patch"]       # C1 columns: scene = patch folder, patch = scene number
        with rasterio.open(os.path.join(a.root, "enmap", folder, scene + ".tif")) as f:
            img = f.read()
        with rasterio.open(os.path.join(a.root, "nlcd", folder, scene + ".tif")) as f:
            lab = f.read(1)
        row[0].imshow(rgb(img, bands))
        row[0].set_title(f"EnMAP true colour (scene {int(scene)})", fontsize=9)
        shown = np.where(lab > 0, lab, np.nan)
        row[1].imshow(shown, cmap=cmap, norm=norm, interpolation="nearest")
        row[1].set_title("NLCD land cover label", fontsize=9)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        present |= set(np.unique(lab[lab > 0]).tolist())
        ok = (lab > 0) & ~(img == NODATA).any(0)
        for c in np.unique(lab[ok]):
            m = ok & (lab == c)
            if m.sum() > 200 and c not in spectra:
                spectra[int(c)] = img[:, m].mean(1) / 10000.0
    handles = [Patch(color=NLCD[c][1], label=f"{c} {NLCD[c][0]}") for c in codes if c in present]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=7.5,
               frameon=False)
    fig.text(0.5, 0.005, CREDIT + "  ·  128 × 128 px at 30 m (3.8 km)", ha="center", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    out1 = os.path.join(a.out, "enmap_examples.png")
    fig.savefig(out1, dpi=200)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    for c in [c for c in (11, 23, 41, 82, 71, 31) if c in spectra][:5]:
        s = spectra[c].copy()
        s[np.r_[False, np.diff(wl) > 25]] = np.nan          # gap at the absorption bands
        ax.plot(wl, s, color=NLCD[c][1] if c not in (12, 71) else "0.4", lw=1.6, label=NLCD[c][0])
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("reflectance")
    ax.set_title("Mean EnMAP spectra of some land cover classes (202 bands)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.5, 0.005, CREDIT, ha="center", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out2 = os.path.join(a.out, "enmap_spectra.png")
    fig.savefig(out2, dpi=200)
    print(f"saved {out1} and {out2}; patches: " + ", ".join(f"{r['scene']}/{r['patch']}" for r in pick))


if __name__ == "__main__":
    main()
