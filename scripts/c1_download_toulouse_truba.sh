#!/bin/bash
# Download the Toulouse Hyperspectral Data Set to TRUBA scratch.
#
# Run ON TRUBA'S TRANSFER SERVER arf-ui4 (172.16.6.14) or arf-ui5 (172.16.6.15) only.
# Allowed by TRUBA support (reply of Nov 2026: "Bu sekilde yapabilirsiniz") for
# downloading with wget/curl on arf-ui4/arf-ui5. Downloads one file at a time.
# Safe to rerun: finished files are skipped, interrupted ones resume.
#
#   nohup bash c1_download_toulouse_truba.sh > ~/toulouse_download.log 2>&1 &
#
# Result: /arf/scratch/$USER/data/toulouse/images/  9 tiles (.bsq + .hdr), ~132 GB
#         /arf/scratch/$USER/data/toulouse/inputs/  4 pre-extracted pixel files, ~3.7 GB
set -u
case "$(hostname)" in
  *ui4*|*ui5*) ;;
  *) echo "Stop: run this on arf-ui4 or arf-ui5 (this is $(hostname))."; exit 1 ;;
esac

BASE=https://huggingface.co/datasets/Romain3Ch216/TlseHypDataSet/resolve/main
ROOT=/arf/scratch/$USER/data/toulouse
mkdir -p "$ROOT/images" "$ROOT/inputs"

TILES="1b_2021-06-15_10-41-20 1c_2021-06-15_10-41-20 1d_2021-06-15_10-41-20
1e_2021-06-15_10-41-20 3a_2021-06-15_11-10-12 3d_2021-06-15_11-10-12
3e_2021-06-15_11-10-12 5c_2021-06-15_11-40-13 9c_2021-06-15_12-56-29"
INPUTS="areas.npy labels_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5
samples_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5 data_pixel_1_images_0_1_2_3_4_5_6_7_8__.hdf5"

get() {  # get <file name> <folder>
  echo "$(date '+%F %T') start  $1"
  if wget -c --tries=20 --waitretry=60 --no-verbose -O "$2/$1" "$BASE/$1"; then
    echo "$(date '+%F %T') done   $1  $(du -h "$2/$1" | cut -f1)"
  else
    echo "$(date '+%F %T') FAILED $1  (rerun the script to resume)"
    FAILED=1
  fi
}

FAILED=0
for f in $INPUTS; do get "$f" "$ROOT/inputs"; done
for t in $TILES; do
  get "TLS_${t}_reflectance_rect.hdr" "$ROOT/images"
  get "TLS_${t}_reflectance_rect.bsq" "$ROOT/images"
done

echo
du -sh "$ROOT/images" "$ROOT/inputs"
if [ "$FAILED" = 0 ]; then echo "ALL DONE $(date '+%F')  (scratch keeps files at most ~30 days)"; else echo "SOME FILES FAILED: rerun"; fi
