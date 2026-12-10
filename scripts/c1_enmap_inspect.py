"""C1 – inspect the unpacked EnMAP-NLCD data on TRUBA (summaries only; no image data is written).

Reports: top-level folders and file counts, image/label pairing, raster shape, bands, data type,
georeferencing (CRS / transform), label values and class counts, scenes and patches per scene.
Writes results/c1_enmap/summary.json and results/c1_enmap/patches.csv (scene, patch, label counts).
Never commit or share the EnMAP data itself; these summaries are fine to commit.

Usage (inside the container, via slurm/c1_enmap_inspect.slurm):
  python scripts/c1_enmap_inspect.py --root /arf/scratch/$USER/data/enmap_nlcd/enmap_nlcd
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
import rasterio


def describe(path):
    with rasterio.open(path) as r:
        a = r.read()
        return dict(file=os.path.relpath(path), bands=r.count, height=r.height, width=r.width,
                    dtype=str(r.dtypes[0]), crs=str(r.crs), transform=list(r.transform)[:6], nodata=r.nodata,
                    min=float(a.min()), max=float(a.max()), mean=float(a.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/c1_enmap")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tops = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)))
    files = {t: sorted(glob.glob(os.path.join(a.root, t, "*", "*.tif"))) for t in tops}
    print("top-level folders:", {t: len(f) for t, f in files.items()})
    img_dir = "enmap" if "enmap" in tops else tops[0]
    lab_dirs = [t for t in tops if t != img_dir]
    print("image folder:", img_dir, " label folder(s):", lab_dirs)

    s = {"folders": {t: len(f) for t, f in files.items()}, "image_dir": img_dir, "label_dirs": lab_dirs}
    rel = lambda p, t: os.path.relpath(p, os.path.join(a.root, t))
    img_rel = {rel(p, img_dir) for p in files[img_dir]}
    for t in lab_dirs:
        lab_rel = {rel(p, t) for p in files[t]}
        s[f"pairs_{t}"] = dict(both=len(img_rel & lab_rel), image_only=len(img_rel - lab_rel),
                               label_only=len(lab_rel - img_rel))
        print(f"pairing with {t}:", s[f"pairs_{t}"])

    s["image_examples"] = [describe(p) for p in files[img_dir][:3]]
    for e in s["image_examples"]:
        print("image:", e)
    rows = []
    for t in lab_dirs:
        s[f"label_examples_{t}"] = [describe(p) for p in files[t][:3]]
        for e in s[f"label_examples_{t}"]:
            print("label:", e)
        total = collections.Counter()
        for p in files[t]:                                    # labels are small: read them all
            with rasterio.open(p) as r:
                v, c = np.unique(r.read(1), return_counts=True)
            cnt = dict(zip(v.tolist(), c.tolist()))
            total.update(cnt)
            scene, patch = rel(p, t).split(os.sep)
            rows.append(dict(folder=t, scene=scene, patch=patch.replace(".tif", ""),
                             n_classes=len(cnt), majority=max(cnt, key=cnt.get),
                             counts=json.dumps(cnt)))
        s[f"label_values_{t}"] = {int(k): int(v) for k, v in sorted(total.items())}
        print(f"label values in {t} (value: pixels):", s[f"label_values_{t}"])

    per_scene = collections.Counter(rel(p, img_dir).split(os.sep)[0] for p in files[img_dir])
    n = np.array(list(per_scene.values()))
    s["scenes"] = dict(n=len(per_scene), patches_min=int(n.min()), patches_median=float(np.median(n)),
                       patches_max=int(n.max()), scenes_with_1_patch=int((n == 1).sum()))
    print("scenes:", s["scenes"])
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    if rows:
        import csv
        with open(os.path.join(a.out, "patches.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"written to {a.out}/")


if __name__ == "__main__":
    main()
