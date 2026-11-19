"""Download the 4 pre-extracted Toulouse pixel files (about 3.7 GB) from Hugging Face.

Runs on your own computer. Files land in <root>/inputs/, where TlseHypDataSet
looks for them. Safe to rerun: finished files are skipped.

Usage:  python c1_download_toulouse_pixels.py --root data/toulouse
"""
import argparse
import os

from huggingface_hub import hf_hub_download

REPO = "Romain3Ch216/TlseHypDataSet"
FILES = [
    "areas.npy",
    "labels_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5",
    "samples_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5",
    "data_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5",   # the big one, ~3.6 GB
]

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/toulouse")
args = ap.parse_args()
dest = os.path.join(args.root, "inputs")
os.makedirs(dest, exist_ok=True)

for f in FILES:
    print(f"downloading {f} ...")
    path = hf_hub_download(REPO, f, repo_type="dataset", local_dir=dest)
    print(f"  done: {os.path.getsize(path) / 1e9:.2f} GB")
print(f"All files in {dest}/")
