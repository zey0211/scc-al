"""C2 – leak-free Toulouse splits for pixel-level active learning.

Runs on your own computer (needs the pixel files from C1 and, once, the 9 small
.hdr headers of the image tiles, downloaded here from Hugging Face).

For each standard split it builds
  pool      query pool = official "train" + "labeled_pool" groups (labelled pixels)
  val       small validation set: --val-per-class pixels per class (for tuning)
  val_full  all validation pixels (kept for reference, not used for tuning)
  test      all test pixels
saves them to splits/toulouse_split<k>.npz (indices into the pixel files) and checks:
  1. no pixel in two sets            2. no test or validation pixel in the pool
  3. every class in pool, val, test  4. smallest ground distance between sets (m)
Before that it verifies the pixel -> map-coordinate conversion against the
ground-truth polygons.

Usage:  python scripts/c2_toulouse_splits.py --root data/toulouse --splits 2 3 4 5 6
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import geopandas as gpd
import importlib_resources
from scipy.spatial import cKDTree
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet
from TlseHypDataSet.utils.dataset import DisjointDataSplit

REPO = "Romain3Ch216/TlseHypDataSet"
N_CLASSES = 32


def read_map_info(hdr_path):
    """ENVI header 'map info' -> (ref_col, ref_row, ref_x, ref_y, dx, dy), 1-based reference pixel."""
    txt = open(hdr_path, encoding="latin1").read()
    m = re.search(r"map info\s*=\s*\{([^}]*)\}", txt, re.IGNORECASE)
    if not m:
        raise ValueError(f"no 'map info' in {hdr_path}")
    parts = [p.strip() for p in m.group(1).split(",")]
    if any("rotation" in p.lower() for p in parts):
        rot = [p for p in parts if "rotation" in p.lower()][0]
        if float(rot.split("=")[1]) != 0:
            raise ValueError(f"rotated image not supported: {rot}")
    ref_col, ref_row, ref_x, ref_y, dx, dy = map(float, parts[1:7])
    return ref_col, ref_row, ref_x, ref_y, dx, dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--splits", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-splits", default="splits")
    ap.add_argument("--out", default="results/c2")
    args = ap.parse_args()
    os.makedirs(args.out_splits, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ds = TlseHypDataSet(args.root, pred_mode="pixel", patch_size=1)
    samples = ds.samples
    labels = np.asarray(ds.h5py_labels[()]).reshape(len(samples), -1)[:, 0].astype(int)
    labelled = (labels >= 1) & (labels <= N_CLASSES)
    img, col, row = samples[:, 0].astype(int), samples[:, 2], samples[:, 3]

    # ---- map coordinates of every pixel (centre) ---------------------------------
    img_dir = os.path.join(args.root, "images")
    os.makedirs(img_dir, exist_ok=True)
    X = np.full(len(samples), np.nan)
    Y = np.full(len(samples), np.nan)
    for i, name in enumerate(ds.images_path):           # library order = image id
        hdr = os.path.join(img_dir, name + ".hdr")
        if not os.path.exists(hdr):
            from huggingface_hub import hf_hub_download
            hf_hub_download(REPO, name + ".hdr", repo_type="dataset", local_dir=img_dir)
        rc, rr, rx, ry, dx, dy = read_map_info(hdr)
        sel = img == i
        X[sel] = rx + (col[sel] + 0.5 - (rc - 1)) * dx
        Y[sel] = ry - (row[sel] + 0.5 - (rr - 1)) * dy

    # ---- verify the conversion: labelled pixels must fall in their own polygons ----
    gt = gpd.read_file(importlib_resources.files("TlseHypDataSet.ground_truth").joinpath("ground_truth.shp"))
    gt = gt[gt["Material"] > 0]
    chk = rng.choice(np.where(labelled)[0], 2000, replace=False)
    pts = gpd.GeoDataFrame({"label": labels[chk]}, geometry=gpd.points_from_xy(X[chk], Y[chk]), crs=gt.crs)
    near = gpd.sjoin_nearest(pts, gt[["Material", "geometry"]], how="left", distance_col="dist")
    near = near[~near.index.duplicated()]
    inside = (near["dist"] <= 1.0) & (near["Material"].astype(int) == near["label"])
    print(f"[coordinates] {inside.mean():.1%} of 2,000 checked pixels lie within 1 m of a polygon "
          f"of their own class (median distance {near['dist'].median():.2f} m)")
    coords_ok = inside.mean() >= 0.95
    if not coords_ok:
        print("  WARNING: coordinate conversion looks wrong; distances below are not reliable")

    # ---- splits --------------------------------------------------------------------
    rows, gate_ok = [], True
    for k in args.splits:
        idx = DisjointDataSplit(ds, split=ds.standard_splits[k - 1]).indices_
        pool = np.sort(np.concatenate([idx["train"], idx["labeled_pool"]]))
        val_full, test = np.sort(idx["validation"]), np.sort(idx["test"])
        pool, val_full, test = (a[labelled[a]] for a in (pool, val_full, test))
        val = []
        for c in range(1, N_CLASSES + 1):
            cand = val_full[labels[val_full] == c]
            val.append(rng.choice(cand, min(args.val_per_class, len(cand)), replace=False))
        val = np.sort(np.concatenate(val))

        overlap = (len(np.intersect1d(pool, test)) + len(np.intersect1d(pool, val_full))
                   + len(np.intersect1d(val_full, test)))
        present = {n: set(np.unique(labels[a])) for n, a in [("pool", pool), ("val", val), ("test", test)]}
        missing = {n: sorted(set(range(1, N_CLASSES + 1)) - s) for n, s in present.items()}
        all_classes = not any(missing.values())

        def min_dist(a, b):
            return float(cKDTree(np.c_[X[b], Y[b]]).query(np.c_[X[a], Y[a]], k=1)[0].min())
        d_pt, d_pv, d_vt = min_dist(test, pool), min_dist(val_full, pool), min_dist(test, val_full)
        ok = overlap == 0 and all_classes
        gate_ok &= ok
        rows.append(dict(split=k, pool=len(pool), val=len(val), val_full=len(val_full), test=len(test),
                         overlap=overlap, all_classes=all_classes,
                         min_dist_test_pool_m=round(d_pt, 1), min_dist_val_pool_m=round(d_pv, 1),
                         min_dist_test_val_m=round(d_vt, 1), check="OK" if ok else "FAIL"))
        np.savez_compressed(os.path.join(args.out_splits, f"toulouse_split{k}.npz"),
                            pool=pool, val=val, val_full=val_full, test=test,
                            seed=args.seed, val_per_class=args.val_per_class)
        if not all_classes:
            print(f"  split {k}: missing classes {missing}")

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "toulouse_split_checks.csv"), index=False)
    print("\n" + table.to_string(index=False))
    print("\nSmallest ground distance between sets is in metres; at 1 m per pixel, a square patch")
    print("of side s stays inside its own set when s/2 < that distance (for single pixels any >0 is fine).")
    print(f"\nGate C2 (no overlap, all classes everywhere, coordinates verified): "
          f"{'PASSED' if gate_ok and coords_ok else 'NOT PASSED'}")
    print(f"Split files in {args.out_splits}/, checks in {args.out}/")


if __name__ == "__main__":
    main()
