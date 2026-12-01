#!/bin/bash
# C4: supervised upper bound, ViT-S on all query-pool labels, splits 2-4, pretrained + scratch.
# Submit from the repo copy in scratch:   cd /arf/scratch/$USER/scc-al && sbatch slurm/c4_upper_bound.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c4_upper_bound.slurm
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c4_upper
#SBATCH -o c4_upper_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
for split in 2 3 4; do
  for init in pretrained scratch; do
    apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
      scripts/c4_upper_bound.py --root /arf/scratch/$USER/data/toulouse \
      --cache /arf/scratch/$USER/data/spectralearth --split $split --init $init --out results/c4
  done
done
echo "ALL C4 RUNS FINISHED $(date)"
