"""C1 gate – do the Toulouse labels line up with the image? (visual check)

Reads a window of a real image tile (.bsq) directly, draws it in natural colour and
draws the ground-truth polygons (shipped with TlseHypDataSet) on top, coloured by
class. The window is placed where the tile has the most labelled polygons.

Runs on TRUBA as a job (inside the scc-al container), not on the login server.
Light: reads 3 bands of a few hundred pixels per tile.

Usage:  python scripts/c1_label_overlay.py --root /arf/scratch/$USER/data/toulouse \
            --tiles 1b 3d --out results/c1
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
import importlib_resources
import rasterio
from rasterio.windows import Window, bounds as window_bounds
from shapely.geometry import box

RGB_UM = (0.64, 0.55, 0.47)   # red, green, blue wavelengths (micrometres)


def band_table():
    """Wavelength (um) and usable flag of the 420 raw bands, from the library metadata."""
    path = importlib_resources.files("TlseHypDataSet").joinpath("metadata/tlse_metadata.txt")
    rows = [l.split() for l in path.read_text().splitlines()[1:] if l.strip()]
    wv = np.array([float(r[0]) for r in rows])
    good = np.array([r[1] == "True" for r in rows])
    return wv, good


def stretch(img):
    out = np.zeros_like(img, dtype=float)
    for i in range(img.shape[0]):
        b = img[i]
        v = b[b > 0]
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
        out[i] = np.clip((b - lo) / max(hi - lo, 1e-9), 0, 1)
    return np.transpose(out, (1, 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tiles", nargs="+", default=["1b", "3d"])
    ap.add_argument("--size", type=int, default=500, help="window size in pixels (= metres)")
    ap.add_argument("--out", default="results/c1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gt = gpd.read_file(importlib_resources.files("TlseHypDataSet.ground_truth").joinpath("ground_truth.shp"))
    gt = gt[gt["Material"] > 0]
    wv, good = band_table()
    rgb_bands = [int(np.argmin(np.where(good, np.abs(wv - w), np.inf))) + 1 for w in RGB_UM]
    print(f"ground-truth polygons with a class: {len(gt)}; RGB raw bands: {rgb_bands} "
          f"({', '.join(f'{wv[b - 1] * 1000:.0f} nm' for b in rgb_bands)})")

    for tile in args.tiles:
        files = glob.glob(os.path.join(args.root, "images", f"TLS_{tile}_*_reflectance_rect.bsq"))
        if not files:
            print(f"\n[{tile}] no .bsq file found - skipped")
            continue
        with rasterio.open(files[0]) as src:
            print(f"\n[{tile}] {os.path.basename(files[0])}")
            print(f"     {src.width} x {src.height} px, {src.count} bands, {src.dtypes[0]}, "
                  f"pixel {src.res[0]:.2f} m, CRS {src.crs.to_string() if src.crs else 'none'}")
            g = gt.to_crs(src.crs) if (src.crs and gt.crs and src.crs != gt.crs) else gt
            g = g[g.intersects(box(*src.bounds))]
            print(f"     labelled polygons on this tile: {len(g)}")
            if g.empty:
                continue

            # window with the most polygon centroids
            inv = ~src.transform
            cols, rows = zip(*[inv * (p.x, p.y) for p in g.geometry.centroid])
            s = min(args.size, src.width, src.height)
            H, xe, ye = np.histogram2d(cols, rows, bins=[max(src.width // s, 1), max(src.height // s, 1)],
                                       range=[[0, src.width], [0, src.height]])
            i, j = np.unravel_index(np.argmax(H), H.shape)
            col0 = int(min(max((xe[i] + xe[i + 1]) / 2 - s / 2, 0), src.width - s))
            row0 = int(min(max((ye[j] + ye[j + 1]) / 2 - s / 2, 0), src.height - s))
            win = Window(col0, row0, s, s)
            img = src.read(rgb_bands, window=win).astype(float)
            if np.issubdtype(np.dtype(src.dtypes[0]), np.integer):
                img = img / 1e4                                  # stored as reflectance x 10,000
            left, bottom, right, top = window_bounds(win, src.transform)

        gw = g.clip(box(left, bottom, right, top))
        classes = sorted(gw["Material"].astype(int).unique())
        print(f"     window: col {col0}, row {row0}, {s} px; polygons in window: {len(gw)}, "
              f"classes: {classes}")
        print(f"     reflectance in window: {np.nanmin(img):.3f} to {np.nanmax(img):.3f}")

        rgb = stretch(img)
        cmap = plt.get_cmap("tab20", 32)
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
        for ax in axes:
            ax.imshow(rgb, extent=(left, right, bottom, top))
            ax.set_xticks([]); ax.set_yticks([])
        for c in classes:
            gw[gw["Material"].astype(int) == c].boundary.plot(ax=axes[1], color=cmap(c - 1), linewidth=1.2,
                                                               label=str(c))
        axes[0].set_title(f"Tile {tile}: natural colour, {s} m x {s} m")
        axes[1].set_title("Same window with labelled polygons (colour = class id)")
        axes[1].legend(fontsize=7, ncol=2, loc="upper right", title="class")
        plt.tight_layout()
        out = os.path.join(args.out, f"toulouse_label_overlay_{tile}.png")
        plt.savefig(out, dpi=130)
        plt.close(fig)
        print(f"     saved {out}")


if __name__ == "__main__":
    main()
