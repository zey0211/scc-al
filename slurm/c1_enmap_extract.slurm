#!/bin/bash
# C1 (EnMAP-NLCD): unpack enmap_nlcd.tar.gz in scratch and describe what is inside.
# Never commit or share the data itself (EnMAP license); only summaries and split files go into Git.
# Submit from the repo copy in scratch:
#   cd /arf/scratch/$USER/scc-al && pwd && sbatch slurm/c1_enmap_extract.slurm
# Before the first submit (run exactly as written):  sed -i "s/KULLANICI_ADI/$USER/" slurm/c1_enmap_extract.slurm
#SBATCH -p debug
#SBATCH -C barbun
#SBATCH -A KULLANICI_ADI
#SBATCH -J enmap_x
#SBATCH -o enmap_extract_%j.out
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --time=01:30:00

D=/arf/scratch/$USER/data/enmap_nlcd
cd "$D" || exit 1
echo "archive: $(stat -c %s enmap_nlcd.tar.gz) bytes"
date
tar -xzf enmap_nlcd.tar.gz && echo "EXTRACT OK" || { echo "EXTRACT FAILED"; exit 1; }
date
echo "--- size and file count (without the archive)"
du -sh --exclude=enmap_nlcd.tar.gz .
find . -type f ! -name enmap_nlcd.tar.gz | wc -l
echo "--- folders (3 levels)"
find . -maxdepth 3 -type d | sort | head -40
echo "--- file types"
find . -type f ! -name enmap_nlcd.tar.gz | sed 's/.*\.//' | sort | uniq -c
echo "--- example files"
find . -type f ! -name enmap_nlcd.tar.gz | sort | head -15
echo "--- split / metadata files"
find . -type f \( -name "*.csv" -o -name "*.txt" -o -name "*.json" -o -name "*.yaml" \) | head -20
echo "ALL DONE $(date)"
