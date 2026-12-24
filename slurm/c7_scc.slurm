#!/bin/bash
# C7: our method (scc) with the setting chosen in C6, pretrained and from scratch, 3 seeds, on ONE split
# (given as argument). Same low-budget protocol as the C5 baselines: 1 label per class, 32 per round, 15 rounds.
# Setting (22 Dec): alpha 1, beta 0.5, gamma 0.5, sigma_g 30 m = best mean VALIDATION F1 in the scratch tuning
# on split 2 (scripts/c6_tune_summary.py); used unchanged for pretrained and for every split.
# 6 runs of about 12 min each (measured in c6_tune) = about 70 min, so the limit is 2 h.
# Submit from the repo copy in scratch, one split at a time (three short jobs wait less than one long job):
#   cd /arf/scratch/$USER/scc-al && pwd && for s in 2 3 4; do sbatch slurm/c7_scc.slurm $s; done
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c7_scc.slurm
# Afterwards, on your computer:
#   python scripts/c5_summary.py --dir results/c5_low results/c7
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c7_scc
#SBATCH -o c7_scc_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

SPLIT=${1:?give the split number, e.g. sbatch slurm/c7_scc.slurm 2}
PRE_LR=1e-4      # pretrained learning rate, chosen on validation in C4 (3e-5 was worse)

cd "$SLURM_SUBMIT_DIR"
for seed in 0 1 2; do
  for init in pretrained scratch; do
    LR=""; [ "$init" = pretrained ] && LR="--lr $PRE_LR"
    apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
      scripts/c5_active_learning.py --root /arf/scratch/$USER/data/toulouse \
      --cache /arf/scratch/$USER/data/spectralearth --split $SPLIT --init $init --method scc $LR \
      --alpha 1 --beta 0.5 --gamma 0.5 --sigma-g 30 \
      --seed-per-class 1 --batch 32 --rounds 15 --seed $seed --out results/c7
  done
done
echo "ALL C7 RUNS FOR SPLIT $SPLIT FINISHED $(date)"
