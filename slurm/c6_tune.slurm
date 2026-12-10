#!/bin/bash
# C6 tuning: our method (scc) on split 2, pretrained AND scratch, small grid of weights and map distance,
# low-budget protocol (1 per class, 32 per round, 15 rounds), 2 seeds per setting.
# Judged ONLY on validation F1 (val_f1 column), never on test: scripts/c6_tune_summary.py
# Submit from the repo copy in scratch:  cd /arf/scratch/$USER/scc-al && pwd && sbatch slurm/c6_tune.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c6_tune.slurm
#SBATCH -p akya-cuda
#SBATCH -A KULLANICI_ADI
#SBATCH -J c6_tune
#SBATCH -o c6_tune_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=09:00:00

cd "$SLURM_SUBMIT_DIR"
run() {
  apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python \
    scripts/c5_active_learning.py --root /arf/scratch/$USER/data/toulouse \
    --cache /arf/scratch/$USER/data/spectralearth --split 2 --method scc \
    --seed-per-class 1 --batch 32 --rounds 15 --alpha 1 "$@" --out results/c6_tune
}
for init in scratch pretrained; do
for seed in 0 1; do
for beta in 0.5 1; do
  run --init $init --seed $seed --beta $beta --gamma 0                       # no spatial penalty (map distance unused)
  for gamma in 0.5 1 2; do
    for sg in 10 30; do
      run --init $init --seed $seed --beta $beta --gamma $gamma --sigma-g $sg
    done
  done
done
done
done
echo "ALL C6 TUNING RUNS FINISHED $(date)"
