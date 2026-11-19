# scc-al — Spatially Conditioned Coverage for Active Learning

Course + IGARSS 2027 project. Checkpoints: see the project doc.
Compute: TRUBA (ARF cluster), GPU queue `akya-cuda` (V100 16 GB).

## Status

- C0 passed on 19 Nov 2026: akya-cuda V100 16 GB, PyTorch 2.1.0 (TRUBA module),
  small-ViT train step 454 ms, peak GPU memory 0.81 GB.

## Running a job on TRUBA

1. Turn on OpenVPN (TRUBA profile, TRUBA username + password).
2. Copy the code from your Mac to scratch (ui4/ui5 are the transfer servers):
   ```bash
   scp -r scc-al KULLANICI_ADI@172.16.6.14:/arf/scratch/KULLANICI_ADI/
   ```
3. Log in and submit from scratch (never run Python on the login server itself):
   ```bash
   ssh KULLANICI_ADI@172.16.6.11
   cd /arf/scratch/$USER/scc-al
   sed -i "s/KULLANICI_ADI/$USER/" c0_truba.slurm   # run exactly as written
   pwd                      # must start with /arf/scratch/
   sbatch c0_truba.slurm
   squeue -u $USER          # PD = waiting, R = running; gone = finished
   cat c0_check_*.out
   ```

## TRUBA rules that affect this repo

- **Jobs are submitted only from `/arf/scratch/$USER/...`.** Submitting from the home
  folder is rejected, and running jobs outside scratch can get the account blocked for
  several days. Before every `sbatch`: `pwd` must start with `/arf/scratch/`.
- Scratch files are deleted after 30 days: the master copy of the code lives on the Mac
  and in Git; scratch only holds a copy to run.
- Only run the applications named in the TRUBA application (Python, PyTorch, Apptainer).
  Anything else: email trubadestek@tubitak.gov.tr first.
- TRUBA is not for developing code. Write and debug on your own computer with small data;
  copy finished scripts to TRUBA and run them there with `sbatch`.
- Every paper/report using TRUBA results must include the TRUBA acknowledgement:
  "The numerical calculations reported in this paper were fully/partially performed at
  TUBITAK ULAKBIM, High Performance and Grid Computing Center (TRUBA resources)."
- The account is personal; never share the TRUBA password.
- No pip/conda installs into /arf. PyTorch etc. come from
  `module load apps/truba-ai/gpu-2024.0`; extra packages (TlseHypDataSet, wandb,
  rasterio) go into an Apptainer container, built inside an `srun` debug session, not on the UI server.
- Data in `/arf/scratch/$USER` (2 TB quota, files deleted after 30 days).
  Code and split files live in Git; results are backed up off TRUBA.

## Repo layout (grows from C1 on)

```
data/       datasets (git-ignored; on TRUBA a link to /arf/scratch/$USER/data)
weights/    SpectralEarth checkpoints (git-ignored)
splits/     split files — committed (C2)
src/        loaders, models, AL loop, selection methods
scripts/    one script per experiment / check
slurm/      job scripts
```
