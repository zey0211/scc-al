#!/bin/bash
# Gate C0 on TRUBA: run one GPU check on an akya-cuda node (V100 16 GB).
# RULE: jobs MUST be submitted from /arf/scratch/$USER/... (TRUBA rejects
# others and may block accounts that run jobs elsewhere for several days).
#     cd /arf/scratch/$USER/scc-al
# Before the first submit, put your TRUBA username in the -A line
# (run exactly as written, do not change KULLANICI_ADI here):
#     sed -i "s/KULLANICI_ADI/$USER/" slurm/c0_truba.slurm
# Submit (from the repo root):   sbatch slurm/c0_truba.slurm
# Watch:    squeue -u $USER
# Result:   cat c0_check_<jobid>.out
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c0_check
#SBATCH -o c0_check_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

module purge
module load apps/truba-ai/gpu-2024.0

echo "Node: $(hostname)"
nvidia-smi
python -c "import torch; print('torch', torch.__version__)"

# Datasets will live in scratch (2 TB quota; files older than 30 days are deleted)
mkdir -p /arf/scratch/$USER/data
python scripts/c0_check.py --data-dir /arf/scratch/$USER/data
