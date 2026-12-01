#!/bin/bash
# C1 gate: draw Toulouse labels over real image tiles (light CPU job, ~minutes).
# Submit from the repo copy in scratch:  cd /arf/scratch/$USER/scc-al && sbatch slurm/c1_label_overlay.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c1_label_overlay.slurm
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A KULLANICI_ADI
#SBATCH -J c1_overlay
#SBATCH -o c1_overlay_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --time=00:30:00

cd "$SLURM_SUBMIT_DIR"
apptainer exec --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
    scripts/c1_label_overlay.py --root /arf/scratch/$USER/data/toulouse --tiles 1b 3d 9c --out results/c1
