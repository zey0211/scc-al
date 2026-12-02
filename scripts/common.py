"""Shared code for the active learning scripts (C5 onwards): Toulouse pixel data in
EnMAP units, the ViT-S classifier, and training/prediction helpers."""
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_sensor_fit import SpecViTSmall, resampling_matrix, fetch, GITHUB, SHARE, SHARE_TOKEN, FOLDER  # noqa: E402
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet  # noqa: E402

N_CLASSES = 32


class ToulousePixels:
    """Labels, pixel spectra (converted to normalised EnMAP bands) and split indices."""

    def __init__(self, root, cache, splits_dir, split, subset=None):
        ds = TlseHypDataSet(root, pred_mode="pixel", patch_size=1)
        self.labels = np.asarray(ds.h5py_labels[()]).reshape(len(ds.samples), -1)[:, 0].astype(int)
        sp = np.load(os.path.join(splits_dir, f"toulouse_split{split}.npz"))
        self.sets = {"pool": sp["pool"], "val": sp["val"], "val_full": sp["val_full"], "test": sp["test"]}
        if subset:                                   # trial mode: keep a few pixels per set
            rng = np.random.default_rng(0)
            self.sets = {k: np.sort(rng.choice(v, min(subset, len(v)), replace=False)) for k, v in self.sets.items()}
        need = np.unique(np.concatenate(list(self.sets.values())))
        if subset:
            raw = np.asarray(ds.h5py_data[need], dtype=np.float32).reshape(len(need), -1)
        else:
            raw = np.asarray(ds.h5py_data[()], dtype=np.float32).reshape(len(self.labels), -1)[need]
        tab = np.genfromtxt(fetch(GITHUB + "data/enmap_bands_remapped.csv", os.path.join(cache, "enmap_bands.csv")),
                            delimiter=",", names=True)
        mu = np.load(fetch(GITHUB + "data/statistics/mu.npy", os.path.join(cache, "mu.npy")))
        sd = np.load(fetch(GITHUB + "data/statistics/sigma.npy", os.path.join(cache, "sigma.npy")))
        wv = ds.wv_[ds.bbl_].astype(float)
        wv = wv * 1000 if wv.max() < 10 else wv
        W, covered = resampling_matrix(wv, tab["center_nm"].astype(float), tab["fwhm_nm"].astype(float))
        x = (raw * 10000.0) @ W.T.astype(np.float32)
        x = (x - mu) / sd
        x[:, ~covered] = 0.0
        self.X = torch.from_numpy(x.astype(np.float32))      # rows follow `need`
        self.row = {int(i): j for j, i in enumerate(need)}
        self.ds = ds

    def x(self, ind):
        return self.X[[self.row[int(i)] for i in ind]]

    def y(self, ind):
        return torch.from_numpy(self.labels[np.asarray(ind)] - 1)    # classes 0..31


class Classifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(384, N_CLASSES)

    def features(self, x):                      # (batch, 202, P, P) -> (batch, 384)
        b = self.backbone
        tokens = b.vit_core.forward_features(b.spectral_adapter(x))
        return tokens[:, b.vit_core.num_prefix_tokens:].mean(dim=1)

    def forward(self, x):
        return self.head(self.features(x))


def load_backbone(init, cache, ckpt="dino"):
    bb = SpecViTSmall()
    if init == "pretrained":
        path = fetch(SHARE.format(FOLDER["vit_s"], ckpt), os.path.join(cache, f"{FOLDER['vit_s']}_{ckpt}.pth"),
                     SHARE_TOKEN)
        res = bb.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
        assert not res.missing_keys and not res.unexpected_keys, res
    return bb


def as_patch(x, patch):
    return x[:, :, None, None].expand(-1, -1, patch, patch).contiguous()


def train(model, X, Y, steps, lr, batch, patch, dev, seed=0):
    """Fixed number of steps; class-weighted loss (1/sqrt(count)); AdamW + one-cycle."""
    g = torch.Generator().manual_seed(seed)
    counts = torch.bincount(Y, minlength=N_CLASSES).float()
    w = 1.0 / torch.sqrt(counts.clamp(min=1))
    w = (w / w[counts > 0].mean()).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    amp = dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(X), (min(batch, len(X)),), generator=g)
        xb, yb = as_patch(X[idx], patch).to(dev), Y[idx].to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            loss = loss_fn(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()


@torch.no_grad()
def predict(model, X, patch, dev, batch=2048, feats=False):
    """Softmax probabilities (and 384-d features if feats=True) for all rows of X."""
    model.eval()
    P, F = [], []
    amp = dev.type == "cuda"
    for i in range(0, len(X), batch):
        xb = as_patch(X[i:i + batch], patch).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            h = model.features(xb)
            p = torch.softmax(model.head(h).float(), dim=1)
        P.append(p.cpu())
        if feats:
            F.append(h.float().cpu())
    return (torch.cat(P), torch.cat(F)) if feats else torch.cat(P)
