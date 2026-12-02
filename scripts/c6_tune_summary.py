"""C6 – rank the tuning runs by VALIDATION F1 only (mean val_f1 over all rounds = area under
the validation learning curve). Test columns are not shown, so tuning cannot peek at test.

Usage:  python scripts/c6_tune_summary.py --dir results/c6_tune
"""
import argparse
import glob
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/c6_tune")
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "*.csv"))):
        d = pd.read_csv(f)
        rows.append(dict(setting=os.path.basename(f).replace(".csv", ""), rounds=len(d),
                         val_auc=d["val_f1"].mean(), val_last=d["val_f1"].iloc[-1],
                         query_s=d["query_s"].mean()))
    t = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    print(t.to_string(index=False, float_format="%.4f"))
    t.to_csv(os.path.join(a.dir, "summary_val_only.csv"), index=False)


if __name__ == "__main__":
    main()
