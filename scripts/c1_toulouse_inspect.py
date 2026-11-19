"""C1 – first look at the Toulouse Hyperspectral Data Set (pixel files only).

Runs on your own computer, not on TRUBA. Needs the 4 pre-extracted files from
Hugging Face in <root>/inputs/ (see README). Writes to <out>:
  - toulouse_class_counts.csv  pixels per class, per standard split and set
  - toulouse_mean_spectra.png  mean reflectance spectrum of 6 classes
  - toulouse_pixel_map.png     labelled pixel positions on one tile, coloured by set
and prints a C1 gate check: every class has >= 20 pixels in every query pool.

Usage:  python c1_toulouse_inspect.py --root data/toulouse --out results/c1
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet
from TlseHypDataSet.utils.dataset import DisjointDataSplit

MIN_POOL_PIXELS = 20          # C1 gate: per class, in the query pool
SETS = ["query_pool", "validation", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--out", default="results/c1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = TlseHypDataSet(args.root, pred_mode="pixel", patch_size=1)
    names = ds.land_cover_nomenclature            # {1: 'Orange tile', ...}
    n_cls = len(names)

    # ---- 1. What is in the files -------------------------------------------
    samples = ds.samples                          # columns: image, group, col, row, ...
    labels = np.asarray(ds.h5py_labels[()])
    labels = labels.reshape(len(labels), -1)[:, 0].astype(int)   # land-cover column
    is_cls = (labels >= 1) & (labels <= n_cls)
    print(f"pixels in files     : {len(samples):,}")
    wv = ds.wv_[ds.bbl_]
    wv = wv * 1000 if wv.max() < 10 else wv      # metadata may be in micrometres
    print(f"spectral bands      : {ds.h5py_data.shape[-1]}  ({wv.min():.0f}-{wv.max():.0f} nm)")
    print(f"data shape / dtype  : {ds.h5py_data.shape} / {ds.h5py_data.dtype}")
    print(f"labelled, class 1-{n_cls}: {is_cls.sum():,}")
    other, n_other = np.unique(labels[~is_cls], return_counts=True)
    print(f"other label values  : {dict(zip(other.tolist(), n_other.tolist()))}")
    print(f"unlabelled (group -1): {(samples[:, 1] == -1).sum():,}")
    print(f"image tiles         : {np.unique(samples[:, 0]).astype(int).tolist()}")

    # ---- 2. Pixels per class, per split and set -------------------------------
    rows = []
    missing = []
    gate_ok = True
    for k, split in enumerate(ds.standard_splits, start=1):
        idx = DisjointDataSplit(ds, split=split).indices_
        sets = {
            "query_pool": np.concatenate([idx["train"], idx["labeled_pool"]]),
            "validation": idx["validation"],
            "test": idx["test"],
        }
        for set_name, ind in sets.items():
            lab = labels[ind]
            lab = lab[(lab >= 1) & (lab <= n_cls)]
            counts = np.bincount(lab, minlength=n_cls + 1)[1:n_cls + 1]
            if (counts == 0).any():
                missing.append(f"split {k}, {set_name}: " +
                               ", ".join(names[c + 1] for c in np.where(counts == 0)[0]))
            rows += [{"split": k, "set": set_name, "class_id": c + 1,
                      "class": names[c + 1], "pixels": int(counts[c])}
                     for c in range(n_cls)]
            if set_name == "query_pool" and counts.min() < MIN_POOL_PIXELS:
                gate_ok = False
                low = [names[c + 1] for c in np.where(counts < MIN_POOL_PIXELS)[0]]
                print(f"split {k}: classes under {MIN_POOL_PIXELS} pool pixels: {low}")
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out, "toulouse_class_counts.csv"), index=False)
    wide = table.pivot_table(index=["class_id", "class"], columns=["set"],
                             values="pixels", aggfunc="min")[SETS]
    print("\nSmallest count over the 8 splits, per class and set:")
    print(wide.to_string())
    print("\nClasses with ZERO pixels (macro-F1 cannot score them there):")
    print("\n".join(missing) if missing else "none")

    # ---- 3. Mean spectra of 6 classes (sanity check of the values) ------------
    show = [8, 19, 21, 22, 29, 1]   # dark asphalt, healthy grass, tree, bare soil, water, orange tile
    plt.figure(figsize=(8, 4.5))
    for c in show:
        ind = np.where(labels == c)[0][:5000]
        spec = ds.h5py_data[np.sort(ind)].reshape(len(ind), -1).mean(axis=0)
        plt.plot(wv, spec, ".", ms=2, label=names[c])
    plt.xlabel("wavelength (nm)")
    plt.ylabel("reflectance")
    plt.title("Mean spectrum per class (up to 5,000 pixels each)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "toulouse_mean_spectra.png"), dpi=150)

    # ---- 4. Where the labelled pixels are, split 1, one tile -------------------
    idx = DisjointDataSplit(ds, split=ds.standard_splits[0]).indices_
    tile = int(np.bincount(samples[is_cls, 0].astype(int)).argmax())
    plt.figure(figsize=(7, 7))
    for set_name, ind, col in [("query pool", np.concatenate([idx["train"], idx["labeled_pool"]]), "tab:blue"),
                               ("validation", idx["validation"], "tab:orange"),
                               ("test", idx["test"], "tab:red")]:
        ind = ind[samples[ind, 0] == tile]
        plt.scatter(samples[ind, 2], samples[ind, 3], s=0.2, c=col, label=set_name)
    plt.gca().invert_yaxis()
    plt.gca().set_aspect("equal")
    plt.legend(markerscale=20)
    plt.title(f"Split 1, tile {tile}: labelled pixels by set")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "toulouse_pixel_map.png"), dpi=150)

    print(f"\nC1 gate, >= {MIN_POOL_PIXELS} pool pixels per class in all splits: "
          f"{'OK' if gate_ok else 'NOT MET'}")
    print(f"Outputs written to {args.out}/")


if __name__ == "__main__":
    main()
