#!/bin/bash
# Figures of a few EnMAP-NLCD patches for the presentation (PNG only; the data stays in scratch).
# Submit from the repo copy in scratch:
#   cd /arf/scratch/$USER/scc-al && pwd && sbatch slurm/fig_enmap_examples.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/fig_enmap_examples.slurm
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A KULLANICI_ADI
#SBATCH -J enmap_fig
#SBATCH -o enmap_fig_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --time=00:20:00

cd "$SLURM_SUBMIT_DIR"
apptainer exec --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
  scripts/fig_enmap_examples.py --root /arf/scratch/$USER/data/enmap_nlcd/enmap_nlcd \
  --cache /arf/scratch/$USER/data/spectralearth --out results/fig
echo "ALL DONE $(date)"
