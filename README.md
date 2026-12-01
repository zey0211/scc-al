# scc-al — Spatially Conditioned Coverage for Active Learning

Course + IGARSS 2027 project. Checkpoints and decisions: see the project doc.
Compute: TRUBA (ARF cluster), GPU queue `akya-cuda` (V100 16 GB).

## Layout

```
scc-al/
├── README.md
├── .gitignore
├── requirements-mac.txt     your computer: Python 3.10 environment for development
├── requirements-container.txt  packages inside the TRUBA Apptainer container
├── scripts/                 one script per step or check, named by checkpoint
│   ├── c0_check.py
│   ├── c1_download_toulouse_pixels.py
│   ├── c1_download_toulouse_truba.sh
│   ├── c1_label_overlay.py
│   ├── c1_toulouse_inspect.py
│   └── c3_sensor_fit.py
├── slurm/                   TRUBA job scripts
│   ├── c0_truba.slurm
│   └── c1_label_overlay.slurm
└── results/                 small summary outputs worth keeping (CSV, PNG)
    └── c1/
```

Added later: `src/` (shared code: data loading, model, active learning loop,
selection methods; from C4), `splits/` (split files; C2).
Never committed (see `.gitignore`): `data/`, model weights, `.venv/`, large outputs.

## Status

- C0 passed on 19 Nov 2026: akya-cuda V100 16 GB, PyTorch 2.1.0 (TRUBA module),
  small-ViT train step 454 ms, peak GPU memory 0.81 GB.
- C1, Toulouse (20 Nov 2026): 380,232 labelled pixels, 32 classes, 310 bands;
  smallest query-pool class count 39 (gate >= 20 met). Green porous concrete has
  0 test pixels in splits 1 and 8 and 0 validation pixels in split 7.

## On your computer

Run everything from the repository folder:

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-mac.txt
python scripts/c1_download_toulouse_pixels.py --root data/toulouse
python scripts/c1_toulouse_inspect.py --root data/toulouse --out results/c1
python scripts/c3_sensor_fit.py --root data/toulouse          # downloads ~90 MB of weights once
```

## Container on TRUBA (build once)

TRUBA's own Python module lacks the Toulouse library, rasterio and geopandas, and
pip/conda must not install into /arf. So everything runs inside one Apptainer
container, `$HOME/containers/scc-al.sif`, built the way TRUBA documents it: from
their miniconda3 base, inside an interactive debug session (never on a login
server). Recipe = `requirements-container.txt` + PyTorch 2.2.2 (CUDA 12.1).

1. On TRUBA (.11): `mkdir -p /arf/scratch/$USER/scc-al`
2. On your computer, from the repository folder:
   `scp -r scripts slurm requirements-container.txt KULLANICI_ADI@172.16.6.14:/arf/scratch/KULLANICI_ADI/scc-al/`
3. On TRUBA, open a debug session (from scratch):
   ```bash
   cd /arf/scratch/$USER
   srun -p debug -C barbun -N 1 -n 1 -c 20 -A $USER -J build --time=01:30:00 --pty /usr/bin/bash -i
   ```
4. Inside the session (prompt shows a compute node, not arf-ui):
   ```bash
   B=/tmp/$USER/build; mkdir -p $B/cache $B/tmp && cd $B
   export APPTAINER_CACHEDIR=$B/cache APPTAINER_TMPDIR=$B/tmp
   cp /arf/sw/containers/miniconda3/miniconda3-container.sif .
   apptainer build --sandbox scc-sandbox miniconda3-container.sif
   mkdir -p scc-sandbox/repo
   apptainer exec --writable --fakeroot --no-home --bind /arf/scratch/$USER/scc-al:/repo scc-sandbox bash -c '
     conda create -y -p /opt/scc -c conda-forge --override-channels python=3.10 &&
     /opt/scc/bin/pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 triton==2.2.0 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple &&
     /opt/scc/bin/pip install --no-cache-dir -r /repo/requirements-container.txt'
   apptainer exec --no-home scc-sandbox /opt/scc/bin/python -c "import torch, TlseHypDataSet, rasterio, geopandas, timm, sklearn; print('OK torch', torch.__version__)"
   mkdir -p $HOME/containers && apptainer build $HOME/containers/scc-al.sif scc-sandbox
   ls -lh $HOME/containers
   cd /tmp && rm -rf $B
   exit
   ```
Use in jobs: `apptainer exec --nv --bind /arf/scratch/$USER $HOME/containers/scc-al.sif /opt/scc/bin/python script.py`
(`--nv` only in GPU jobs).

## Running a job on TRUBA

1. Turn on OpenVPN (TRUBA profile, TRUBA username + password).
2. Copy the code from your computer to scratch (ui4/ui5 are the transfer servers):
   ```bash
   scp -r scripts slurm KULLANICI_ADI@172.16.6.14:/arf/scratch/KULLANICI_ADI/scc-al/
   ```
3. Log in and submit from scratch (never run Python on the login server itself):
   ```bash
   ssh KULLANICI_ADI@172.16.6.11
   cd /arf/scratch/$USER/scc-al
   sed -i "s/KULLANICI_ADI/$USER/" slurm/c0_truba.slurm   # run exactly as written
   pwd                      # must start with /arf/scratch/
   sbatch slurm/c0_truba.slurm
   squeue -u $USER          # PD = waiting, R = running; gone = finished
   cat c0_check_*.out
   ```

## TRUBA rules that affect this repo

- **Jobs are submitted only from `/arf/scratch/$USER/...`.** Submitting from the home
  folder is rejected, and running jobs outside scratch can get the account blocked for
  several days. Before every `sbatch`: `pwd` must start with `/arf/scratch/`.
- Scratch files are deleted after 30 days: the master copy of the code lives on your
  computer and in Git; scratch only holds a copy to run.
- Only run the applications named in the TRUBA application (Python, PyTorch, Apptainer).
  Anything else: email trubadestek@tubitak.gov.tr first.
- TRUBA is not for developing code. Write and debug on your own computer with small data;
  copy finished scripts to TRUBA and run them there with `sbatch`.
- No computing on the login servers; no pip/conda installs into /arf. PyTorch comes from
  `module load apps/truba-ai/gpu-2024.0`; extra packages go into an Apptainer container
  built inside an `srun` debug session.
- Large data in `/arf/scratch/$USER` (2 TB and 500,000 files per user); keep backups
  elsewhere. Do not change the access rights of your home folder.
- Every paper/report using TRUBA results must include the TRUBA acknowledgement:
  "The numerical calculations reported in this paper were fully/partially performed at
  TUBITAK ULAKBIM, High Performance and Grid Computing Center (TRUBA resources)."
- The account is personal; never share the TRUBA password.
