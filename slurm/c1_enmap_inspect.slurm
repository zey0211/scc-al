#!/bin/bash
# C1 (EnMAP-NLCD): describe the unpacked data (folders, raster format, labels, scenes). CPU only.
# Submit from the repo copy in scratch:
#   cd /arf/scratch/$USER/scc-al && pwd && sbatch slurm/c1_enmap_inspect.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c1_enmap_inspect.slurm
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A KULLANICI_ADI
#SBATCH -J enmap_i
#SBATCH -o enmap_inspect_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --time=00:45:00

cd "$SLURM_SUBMIT_DIR"
apptainer exec --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
  scripts/c1_enmap_inspect.py --root /arf/scratch/$USER/data/enmap_nlcd/enmap_nlcd --out results/c1_enmap
echo "ALL DONE $(date)"
