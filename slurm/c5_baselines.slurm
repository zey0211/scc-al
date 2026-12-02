#!/bin/bash
# C5: active learning with the four baselines (random, entropy, badge, probcover),
# pretrained and from scratch, on ONE split (given as argument).
# Submit from the repo copy in scratch, one split at a time:
#   cd /arf/scratch/$USER/scc-al && pwd && sbatch slurm/c5_baselines.slurm 2
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c5_baselines.slurm
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c5_base
#SBATCH -o c5_base_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00

SPLIT=${1:?give the split number, e.g. sbatch slurm/c5_baselines.slurm 2}
PRE_LR=1e-4      # pretrained learning rate: set from the C4 low-lr results before submitting

cd "$SLURM_SUBMIT_DIR"
for init in pretrained scratch; do
  for method in random entropy badge probcover; do
    LR=""; [ "$init" = pretrained ] && LR="--lr $PRE_LR"
    apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
      scripts/c5_active_learning.py --root /arf/scratch/$USER/data/toulouse \
      --cache /arf/scratch/$USER/data/spectralearth --split $SPLIT --init $init --method $method $LR \
      --out results/c5
  done
done
echo "ALL C5 BASELINE RUNS FOR SPLIT $SPLIT FINISHED $(date)"
