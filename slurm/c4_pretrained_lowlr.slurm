#!/bin/bash
# C4 follow-up: pretrained ViT-S with a lower learning rate (3e-5 instead of 1e-4), splits 2-4.
# Submit from the repo copy in scratch:  cd /arf/scratch/$USER/scc-al && sbatch slurm/c4_pretrained_lowlr.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c4_pretrained_lowlr.slurm
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c4_lowlr
#SBATCH -o c4_lowlr_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00

cd "$SLURM_SUBMIT_DIR"
for split in 2 3 4; do
  apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
    scripts/c4_upper_bound.py --root /arf/scratch/$USER/data/toulouse \
    --cache /arf/scratch/$USER/data/spectralearth --split $split --init pretrained --lr 3e-5 \
    --out results/c4_lowlr
done
echo "ALL C4 LOW-LR RUNS FINISHED $(date)"
