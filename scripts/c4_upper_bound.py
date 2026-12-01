"""C4 – supervised upper bound: train the ViT-S on ALL query-pool labels.

For one Toulouse split and one initialisation (pretrained SpectralEarth weights or
random), trains SpectralEarth's ViT-S + a linear head on pixel spectra, picks the
epoch with the best validation macro-F1 (val_full), and reports test macro-F1 / OA.
Also records time per epoch and GPU memory (for the C4 compute budget).

Input per pixel: spectrum converted to EnMAP bands (same as C3), repeated into a
--patch x --patch square. Uses the split files from C2 (splits/toulouse_split<k>.npz).

Quick trial on your computer (required before TRUBA):
  python scripts/c4_upper_bound.py --root data/toulouse --split 2 --init pretrained \
      --epochs 1 --max-train 2000 --max-eval 2000 --out results/c4_trial
On TRUBA: see slurm/c4_upper_bound.slurm
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_sensor_fit import SpecViTSmall, resampling_matrix, fetch, GITHUB, SHARE, SHARE_TOKEN, FOLDER  # noqa: E402
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet  # noqa: E402

N_CLASSES = 32


class Classifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(384, N_CLASSES)

    def forward(self, x):                      # x: (batch, 202, P, P)
        b = self.backbone
        tokens = b.vit_core.forward_features(b.spectral_adapter(x))
        return self.head(tokens[:, b.vit_core.num_prefix_tokens:].mean(dim=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--cache", default="data/spectralearth")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--init", choices=["pretrained", "scratch"], required=True)
    ap.add_argument("--ckpt", default="dino", choices=["moco", "dino", "mae"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 pretrained, 3e-4 scratch")
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=0, help="subsample pool (0 = all); for trials")
    ap.add_argument("--max-eval", type=int, default=0, help="subsample val/test (0 = all); for trials")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/c4")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lr = args.lr or (1e-4 if args.init == "pretrained" else 3e-4)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    tag = f"split{args.split}_{args.init}"
    print(f"[{tag}] device {dev}, lr {lr}, epochs {args.epochs}, batch {args.batch}", flush=True)

    # ---- data -------------------------------------------------------------------
    ds = TlseHypDataSet(args.root, pred_mode="pixel", patch_size=1)
    labels = np.asarray(ds.h5py_labels[()]).reshape(len(ds.samples), -1)[:, 0].astype(int)
    sp = np.load(os.path.join(args.splits_dir, f"toulouse_split{args.split}.npz"))
    sets = {"pool": sp["pool"], "val": sp["val_full"], "test": sp["test"]}
    if args.max_train:
        sets["pool"] = np.sort(rng.choice(sets["pool"], min(args.max_train, len(sets["pool"])), replace=False))
    if args.max_eval:
        for k in ("val", "test"):
            sets[k] = np.sort(rng.choice(sets[k], min(args.max_eval, len(sets[k])), replace=False))
    t0 = time.time()
    need = np.unique(np.concatenate(list(sets.values())))
    if not (args.max_train or args.max_eval):   # full run: read the whole file in one go (fast)
        data = np.asarray(ds.h5py_data[()], dtype=np.float32).reshape(len(labels), -1)
        get = lambda ind: data[ind]
    else:
        chunk = np.asarray(ds.h5py_data[need], dtype=np.float32).reshape(len(need), -1)
        pos = {int(i): j for j, i in enumerate(need)}
        get = lambda ind: chunk[[pos[int(i)] for i in ind]]
    print(f"  pixels: pool {len(sets['pool']):,}, val {len(sets['val']):,}, test {len(sets['test']):,} "
          f"(read in {time.time() - t0:.0f} s)", flush=True)

    # band conversion to EnMAP units + normalisation (same as C3)
    tab = np.genfromtxt(fetch(GITHUB + "data/enmap_bands_remapped.csv", os.path.join(args.cache, "enmap_bands.csv")),
                        delimiter=",", names=True)
    mu = np.load(fetch(GITHUB + "data/statistics/mu.npy", os.path.join(args.cache, "mu.npy")))
    sd = np.load(fetch(GITHUB + "data/statistics/sigma.npy", os.path.join(args.cache, "sigma.npy")))
    wv = ds.wv_[ds.bbl_].astype(float)
    wv = wv * 1000 if wv.max() < 10 else wv
    W, covered = resampling_matrix(wv, tab["center_nm"].astype(float), tab["fwhm_nm"].astype(float))
    def prep(ind):
        x = (get(ind) * 10000.0) @ W.T.astype(np.float32)
        x = (x - mu) / sd
        x[:, ~covered] = 0.0
        return torch.from_numpy(x.astype(np.float32))
    X = {k: prep(v) for k, v in sets.items()}
    Y = {k: torch.from_numpy(labels[v] - 1) for k, v in sets.items()}       # classes 0..31

    # ---- model ------------------------------------------------------------------
    backbone = SpecViTSmall()
    if args.init == "pretrained":
        ckpt = fetch(SHARE.format(FOLDER["vit_s"], args.ckpt),
                     os.path.join(args.cache, f"{FOLDER['vit_s']}_{args.ckpt}.pth"), SHARE_TOKEN)
        res = backbone.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=False)
        assert not res.missing_keys and not res.unexpected_keys, res
    model = Classifier(backbone).to(dev)
    counts = np.bincount(Y["pool"].numpy(), minlength=N_CLASSES).astype(float)
    weight = torch.tensor(1.0 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    weight = weight / weight.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = args.epochs * int(np.ceil(len(X["pool"]) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1)
    use_amp = dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def batches(x):
        for i in range(0, len(x), args.batch):
            yield x[i:i + args.batch][:, :, None, None].expand(-1, -1, args.patch, args.patch).contiguous().to(dev)

    @torch.no_grad()
    def evaluate(name):
        model.eval()
        pred = torch.cat([model(xb).argmax(1).cpu() for xb in batches(X[name])]).numpy()
        y = Y[name].numpy()
        return (float(f1_score(y, pred, average="macro", labels=np.unique(y))),
                float(accuracy_score(y, pred)))

    # ---- train ------------------------------------------------------------------
    log, best = [], {"val_f1": -1}
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(X["pool"]))
        xs, ys = X["pool"][perm], Y["pool"][perm]
        total = 0.0
        for i, xb in enumerate(batches(xs)):
            yb = ys[i * args.batch:(i + 1) * args.batch].to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach()) * len(yb)
        t_epoch = time.time() - t0
        val_f1, val_oa = evaluate("val")
        row = dict(epoch=ep, loss=total / len(xs), val_f1=val_f1, val_oa=val_oa, sec=round(t_epoch, 1))
        if val_f1 > best["val_f1"]:
            test_f1, test_oa = evaluate("test")
            best = dict(epoch=ep, val_f1=val_f1, test_f1=test_f1, test_oa=test_oa)
            row.update(test_f1=test_f1, test_oa=test_oa)
        log.append(row)
        print(f"  epoch {ep:2d}  loss {row['loss']:.3f}  val F1 {val_f1:.3f}  "
              f"{'test F1 %.3f' % row['test_f1'] if 'test_f1' in row else '':<14} {t_epoch:.0f} s", flush=True)

    result = dict(split=args.split, init=args.init, ckpt=args.ckpt if args.init == "pretrained" else None,
                  lr=lr, epochs=args.epochs, batch=args.batch, patch=args.patch,
                  n_pool=len(X["pool"]), n_val=len(X["val"]), n_test=len(X["test"]),
                  best=best, sec_per_epoch=float(np.mean([r["sec"] for r in log])),
                  gpu_peak_gb=(torch.cuda.max_memory_allocated() / 1e9 if use_amp else None), log=log)
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"[{tag}] best epoch {best['epoch']}: val F1 {best['val_f1']:.3f}, "
          f"TEST macro-F1 {best['test_f1']:.3f}, OA {best['test_oa']:.3f}; "
          f"{result['sec_per_epoch']:.0f} s/epoch", flush=True)


if __name__ == "__main__":
    main()
