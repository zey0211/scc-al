"""C6 – map coordinates (UTM 31N, metres) of every Toulouse pixel, for the spatial part of our method.

Same conversion as C2 (checked there against the ground-truth polygons). Run once on your
computer; the result (splits/toulouse_coords.npz, a few MB) is committed and copied to TRUBA
with the code, so TRUBA jobs never need the image headers or internet.

Usage:  python scripts/c6_coords.py --root data/toulouse
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c2_toulouse_splits import read_map_info  # noqa: E402
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--out", default="splits/toulouse_coords.npz")
    a = ap.parse_args()
    ds = TlseHypDataSet(a.root, pred_mode="pixel", patch_size=1)
    s = ds.samples
    img, col, row = s[:, 0].astype(int), s[:, 2], s[:, 3]
    X = np.full(len(s), np.nan)
    Y = np.full(len(s), np.nan)
    for i, name in enumerate(ds.images_path):
        rc, rr, rx, ry, dx, dy = read_map_info(os.path.join(a.root, "images", name + ".hdr"))
        sel = img == i
        X[sel] = rx + (col[sel] + 0.5 - (rc - 1)) * dx
        Y[sel] = ry - (row[sel] + 0.5 - (rr - 1)) * dy
    assert not np.isnan(X).any() and not np.isnan(Y).any(), "some pixels got no coordinates"
    np.savez_compressed(a.out, x=X, y=Y)
    print(f"{len(X):,} pixels; x {X.min():.0f}–{X.max():.0f} m, y {Y.min():.0f}–{Y.max():.0f} m -> {a.out}")


if __name__ == "__main__":
    main()
