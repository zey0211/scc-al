"""C2 (EnMAP-NLCD) – scene-disjoint splits, built only from results/c1_enmap/patches.csv.

Runs on your own computer; needs no EnMAP data (only the C1 summary).
File layout: enmap_nlcd/{enmap,nlcd}/<folder>/<NNNNN>.tif, one patch per folder.
The 5-digit file number NNNNN is taken as the EnMAP scene (1,372 values, up to 11,055;
SpectralEarth has 11,636 scenes). Consecutive scene numbers usually come from the same
acquisition strip and may touch, so scenes are merged into "strips" (runs of consecutive
numbers) and whole strips are assigned to one set. No strip appears in two sets.

Each split k uses a different random assignment of strips:
  pool ~60 %, val ~10 %, test ~30 % of patches (change with --fractions)
Checks: no strip/scene/patch in two sets; every class present in every set; prints the
class pixel share per set. Saves splits/enmap_nlcd_split<k>.npz (patch folder names and scene numbers per set).

Usage:  python scripts/c2_enmap_splits.py --patches results/c1_enmap/patches.csv --splits 1 2 3
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def strips(scene_ids):
    """Map each scene number to a strip id: runs of consecutive numbers form one strip."""
    s = np.sort(np.unique(scene_ids))
    sid = np.concatenate([[0], np.cumsum(np.diff(s) > 1)])
    return dict(zip(s.tolist(), sid.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="results/c1_enmap/patches.csv")
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.6, 0.1, 0.3], help="pool val test")
    ap.add_argument("--out-splits", default="splits")
    ap.add_argument("--out", default="results/c2_enmap")
    a = ap.parse_args()
    os.makedirs(a.out_splits, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)

    d = pd.read_csv(a.patches, dtype={"scene": str, "patch": str})
    # patches.csv columns from C1: folder (=nlcd), scene (=patch folder name), patch (=file number)
    d = d.rename(columns={"scene": "patch_folder", "patch": "scene_str"})
    d["scene"] = d["scene_str"].astype(int)
    st = strips(d["scene"].values)
    d["strip"] = d["scene"].map(st)
    counts = [json.loads(c) for c in d["counts"]]
    classes = sorted({int(k) for c in counts for k in c})
    pix = np.array([[c.get(str(k), 0) for k in classes] for c in counts], dtype=np.int64)
    g = d.groupby("strip").size()
    print(f"{len(d):,} patches, {d['scene'].nunique():,} scenes, {len(g):,} strips "
          f"(patches per strip: median {g.median():.0f}, max {g.max()}); classes {classes}")

    rows, gate_ok = [], True
    names = ["pool", "val", "test"]
    for k in a.splits:
        rng = np.random.default_rng(1000 + k)
        order = rng.permutation(g.index.values)
        cum = np.cumsum(g.loc[order].values) / len(d)
        cuts = np.cumsum(a.fractions)[:2]
        set_of = {s: names[int(np.searchsorted(cuts, c, side="left"))] for s, c in zip(order, cum)}
        d["set"] = d["strip"].map(set_of)
        idx = {n: np.where(d["set"].values == n)[0] for n in names}

        sets_per_strip = d.groupby("strip")["set"].nunique().max()
        sets_per_scene = d.groupby("scene")["set"].nunique().max()
        share = {n: pix[idx[n]].sum(0) / max(pix[idx[n]].sum(), 1) for n in names}
        missing = {n: [c for c, v in zip(classes, pix[idx[n]].sum(0)) if v == 0] for n in names}
        ok = sets_per_strip == 1 and sets_per_scene == 1 and not any(missing.values())
        gate_ok &= ok
        rows.append(dict(split=k, **{f"{n}_patches": len(idx[n]) for n in names},
                         **{f"{n}_strips": d.loc[idx[n], "strip"].nunique() for n in names},
                         scene_in_two_sets=int(sets_per_scene > 1), check="OK" if ok else "FAIL"))
        if any(missing.values()):
            print(f"  split {k}: classes missing {missing}")
        np.savez_compressed(os.path.join(a.out_splits, f"enmap_nlcd_split{k}.npz"),
                            **{n: np.array(d.loc[idx[n], "patch_folder"].tolist(), dtype="U") for n in names},
                            **{f"{n}_scene": d.loc[idx[n], "scene"].values for n in names},
                            classes=np.array(classes))
        sh = pd.DataFrame(share, index=classes).T
        sh.to_csv(os.path.join(a.out, f"class_share_split{k}.csv"))
        if k == a.splits[0]:
            print(f"\nclass pixel share (%) in split {k}:")
            print((100 * sh).round(1).to_string())

    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "enmap_split_checks.csv"), index=False)
    print("\n" + t.to_string(index=False))
    print(f"\nGate C2 EnMAP (no scene or strip in two sets, all classes everywhere): "
          f"{'PASSED' if gate_ok else 'NOT PASSED'}")


if __name__ == "__main__":
    main()
