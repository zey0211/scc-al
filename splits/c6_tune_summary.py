"""C6 – rank the tuning runs by VALIDATION F1 only (mean val_f1 over all rounds = area under
the validation learning curve), averaged over seeds. Test columns are not shown, so tuning cannot peek at test.

Usage:  python scripts/c6_tune_summary.py --dir results/c6_tune
"""
import argparse
import glob
import os
import re

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/c6_tune")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "*_seed*.csv"))):
        d = pd.read_csv(f)
        name = os.path.basename(f).replace(".csv", "")
        rows.append(dict(setting=re.sub(r"_seed\d+$", "", name), init="scratch" if "_scratch_" in name else "pretrained", rounds=len(d),
                         val_auc=d["val_f1"].mean(), val_last=d["val_f1"].iloc[-1],
                         query_s=d["query_s"].mean()))
    t = pd.DataFrame(rows).groupby(["init", "setting"]).agg(
        seeds=("val_auc", "size"), val_auc=("val_auc", "mean"), val_auc_sd=("val_auc", "std"),
        val_last=("val_last", "mean"), query_s=("query_s", "mean")).reset_index()
    t = t.sort_values(["init", "val_auc"], ascending=[True, False])
    print(t.to_string(index=False, float_format="%.4f"))
    t.to_csv(os.path.join(a.dir, "summary_val_only.csv"), index=False)


if __name__ == "__main__":
    main()
