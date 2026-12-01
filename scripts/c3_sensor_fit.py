"""C3 check 1 – does a SpectralEarth model (ViT-S or ResNet-50) accept Toulouse data?

Runs on your own computer (CPU is enough), not on TRUBA.

What it does
  1. Downloads (once) the SpectralEarth ViT-S weights and EnMAP band table/statistics
     into --cache. Weights: SpectralEarth authors' public share; band table and
     statistics: github.com/AABNassim/spectral_earth (data/).
  2. Converts Toulouse spectra (310 bands) to EnMAP's 202 band positions with a
     Gaussian band response, scales to EnMAP units (x 10,000) and normalises with
     SpectralEarth's per-band mean/std. EnMAP bands that no Toulouse band covers
     (outside 436-2402 nm or inside removed water-vapour bands) are set to the mean.
  3. Loads the weights into the model and checks that every weight matched.
  4. Feeds pixels through the model (each pixel repeated into a small square patch,
     because the model splits images into 4 x 4 pixel tokens) and checks the
     embeddings are finite and not collapsed.
  5. Preview of the C3 usefulness test: a linear classifier with --n-train pixels per
     class, scored on test-region pixels, using (a) raw spectra, (b) pretrained
     embeddings, (c) embeddings of the same model with random weights.

Outputs in --out: sensor_fit.json, band_coverage.png

Usage:  python scripts/c3_sensor_fit.py --root data/toulouse                       # ViT-S, MoCo
        python scripts/c3_sensor_fit.py --root data/toulouse --backbone rn50 --ckpt dino
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import timm
from timm.models.vision_transformer import VisionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from TlseHypDataSet.tlse_hyp_data_set import TlseHypDataSet
from TlseHypDataSet.utils.dataset import DisjointDataSplit

GITHUB = "https://raw.githubusercontent.com/AABNassim/spectral_earth/main/"
SHARE = "https://syncandshare.desy.de/public.php/webdav/{}/{}.pth"   # folder, method
FOLDER = {"vit_s": "spec_vit_small", "rn50": "spec_rn50"}
SHARE_TOKEN = "Po5bTPipz6EEHx3"     # public share link from the SpectralEarth README


# ---------------------------------------------------------------------------
# Model: SpectralEarth's spectral ViT-S (Braham et al., 2025). Same layer layout as
# the authors' code so their weight names match: a 3-D convolution "spectral adapter"
# that turns any number of bands into 128 channels, then a standard ViT-S.
# ---------------------------------------------------------------------------
class SpectralAdapter(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv3d(1, 32, (7, 1, 1), stride=(5, 1, 1), padding=(1, 0, 0)), nn.BatchNorm3d(32), nn.ReLU(),
            nn.Conv3d(32, 64, (7, 1, 1), stride=(5, 1, 1), padding=(1, 0, 0)), nn.BatchNorm3d(64), nn.ReLU(),
            nn.Conv3d(64, 128, (5, 1, 1), stride=(3, 1, 1), padding=(1, 0, 0)), nn.BatchNorm3d(128), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, None, None)),
        )

    def forward(self, x):                      # x: (batch, bands, H, W)
        return super().forward(x.unsqueeze(1)).squeeze(2)


class SpecViTSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral_adapter = SpectralAdapter()
        self.vit_core = VisionTransformer(
            img_size=128, patch_size=4, in_chans=128, embed_dim=384, depth=12, num_heads=6,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
            dynamic_img_size=True, num_classes=0)

    @torch.no_grad()
    def embed(self, x):                        # -> (batch, 384): mean of patch tokens
        tokens = self.vit_core.forward_features(self.spectral_adapter(x))
        return tokens[:, self.vit_core.num_prefix_tokens:].mean(dim=1)


class Bottleneck128(nn.Module):
    """First ResNet block of SpectralEarth's spectral ResNet-50: takes the adapter's
    128 channels directly (no stem) and halves the resolution."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(128, 256, 1, bias=False); self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(256)
        self.conv3 = nn.Conv2d(256, 256, 1, bias=False); self.bn3 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Sequential(nn.Conv2d(128, 256, 1, stride=2, bias=False), nn.BatchNorm2d(256))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + self.downsample(x))


class ResNetCore(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model("resnet50", pretrained=False)
        self.layer1 = nn.Sequential(Bottleneck128(), base.layer1[1], base.layer1[2])
        self.layer2, self.layer3, self.layer4 = base.layer2, base.layer3, base.layer4

    def forward(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class SpecResNet50(nn.Module):
    """SpectralEarth's spectral ResNet-50 (Braham et al., 2025), same layer names as the
    authors' code: spectral adapter + ResNet-50 stages without the RGB stem."""
    def __init__(self):
        super().__init__()
        self.spectral_adapter = SpectralAdapter()
        self.resnet = ResNetCore()

    @torch.no_grad()
    def embed(self, x):                        # -> (batch, 2048): global average pool
        return self.resnet(self.spectral_adapter(x)).mean(dim=(2, 3))


MODELS = {"vit_s": SpecViTSmall, "rn50": SpecResNet50}
NAMES = {"vit_s": "ViT-S", "rn50": "ResNet-50"}


# ---------------------------------------------------------------------------
def fetch(url, path, token=None):
    if os.path.exists(path):
        return path
    print(f"downloading {os.path.basename(path)} ...")
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"{token}:".encode()).decode())
    for attempt in range(3):
        with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
            expected = int(r.headers.get("Content-Length") or 0)
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = os.path.getsize(path + ".part")
        if not expected or got == expected:
            os.replace(path + ".part", path)
            return path
        print(f"  incomplete download ({got:,} of {expected:,} bytes), retrying ...")
    raise RuntimeError(f"could not download {url} completely; delete {path}.part and try again")


def resampling_matrix(wv_src, centres, fwhm):
    """Rows: EnMAP bands. Gaussian band response over the source bands, rows sum to 1.
    A row is 'covered' if some source band lies within one FWHM of the centre."""
    sigma = fwhm / 2.355
    W = np.exp(-0.5 * ((wv_src[None, :] - centres[:, None]) / sigma[:, None]) ** 2)
    covered = np.abs(wv_src[None, :] - centres[:, None]).min(axis=1) <= fwhm
    W[~covered] = 0
    W[covered] /= W[covered].sum(axis=1, keepdims=True)
    return W, covered


def ranges(x, mask):
    """Wavelength ranges (nm) of consecutive True entries in mask."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            out.append(f"{x[start]:.0f}-{x[end]:.0f} nm ({end - start + 1} bands)")
            start = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--cache", default="data/spectralearth")
    ap.add_argument("--out", default="results/c3")
    ap.add_argument("--backbone", default="vit_s", choices=["vit_s", "rn50"])
    ap.add_argument("--ckpt", default="moco", choices=["moco", "dino", "mae"],
                    help="pretraining method (ResNet-50: moco or dino only)")
    ap.add_argument("--split", type=int, default=2, help="Toulouse standard split, 1-8")
    ap.add_argument("--n-train", type=int, default=10, help="labelled pixels per class")
    ap.add_argument("--n-test", type=int, default=100, help="test pixels per class")
    ap.add_argument("--patch", type=int, default=None,
                    help="pixel repeated into patch x patch (default: 8 for ViT-S, 16 for ResNet-50)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.backbone == "rn50" and args.ckpt == "mae":
        ap.error("ResNet-50 weights exist only for moco and dino")
    if args.patch is None:
        args.patch = 8 if args.backbone == "vit_s" else 16
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    report = {"backbone": args.backbone, "ckpt": args.ckpt, "patch": args.patch, "split": args.split, "n_train": args.n_train, "n_test": args.n_test}

    # ---- 1. Files ---------------------------------------------------------------
    bands_csv = fetch(GITHUB + "data/enmap_bands_remapped.csv", os.path.join(args.cache, "enmap_bands.csv"))
    mu = np.load(fetch(GITHUB + "data/statistics/mu.npy", os.path.join(args.cache, "mu.npy")))
    sd = np.load(fetch(GITHUB + "data/statistics/sigma.npy", os.path.join(args.cache, "sigma.npy")))
    folder = FOLDER[args.backbone]
    ckpt = fetch(SHARE.format(folder, args.ckpt), os.path.join(args.cache, f"{folder}_{args.ckpt}.pth"), SHARE_TOKEN)
    tab = np.genfromtxt(bands_csv, delimiter=",", names=True)
    centres, fwhm = tab["center_nm"].astype(float), tab["fwhm_nm"].astype(float)

    # ---- 2. Band conversion -------------------------------------------------------
    ds = TlseHypDataSet(args.root, pred_mode="pixel", patch_size=1)
    wv = ds.wv_[ds.bbl_].astype(float)
    wv = wv * 1000 if wv.max() < 10 else wv
    W, covered = resampling_matrix(wv, centres, fwhm)
    report["enmap_bands_covered"] = int(covered.sum())
    report["enmap_bands_missing"] = ranges(centres, ~covered)
    print(f"\n[bands] EnMAP bands covered by Toulouse: {covered.sum()} of {len(centres)}")
    for r in report["enmap_bands_missing"]:
        print(f"        missing: {r}")

    def to_model_input(spectra):               # (n, 310) reflectance -> (n, 202, P, P)
        x = spectra * 10000.0 @ W.T             # EnMAP units
        x = (x - mu) / sd
        x[:, ~covered] = 0.0                    # = the band mean after normalisation
        x = torch.from_numpy(x.astype(np.float32))
        return x[:, :, None, None].expand(-1, -1, args.patch, args.patch).contiguous()

    # ---- 3. Load weights ----------------------------------------------------------
    model = MODELS[args.backbone]().eval()
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    res = model.load_state_dict(state, strict=False)
    report["missing_keys"], report["unexpected_keys"] = list(res.missing_keys), list(res.unexpected_keys)
    loaded_ok = not res.missing_keys and not res.unexpected_keys
    print(f"\n[weights] {len(state)} tensors in file; missing: {len(res.missing_keys)}, "
          f"unexpected: {len(res.unexpected_keys)} -> {'OK' if loaded_ok else 'CHECK'}")
    for k in (res.missing_keys + res.unexpected_keys)[:10]:
        print(f"          {k}")

    # ---- Pixel sample: n-train per class from the query pool, n-test from test ----
    labels = np.asarray(ds.h5py_labels[()])
    labels = labels.reshape(len(labels), -1)[:, 0].astype(int)
    idx = DisjointDataSplit(ds, split=ds.standard_splits[args.split - 1]).indices_
    pool = np.concatenate([idx["train"], idx["labeled_pool"]])
    def draw(ind, n):
        out = []
        for c in range(1, 33):
            cand = ind[labels[ind] == c]
            out.append(rng.choice(cand, min(n, len(cand)), replace=False))
        return np.sort(np.concatenate(out))
    tr, te = draw(pool, args.n_train), draw(idx["test"], args.n_test)
    def spectra(ind):
        return np.asarray(ds.h5py_data[ind], dtype=np.float64).reshape(len(ind), -1)
    Xtr_raw, Xte_raw, ytr, yte = spectra(tr), spectra(te), labels[tr], labels[te]
    print(f"\n[sample] split {args.split}: {len(tr)} training pixels, {len(te)} test pixels, "
          f"{len(np.unique(yte))} classes in test")

    # resampling picture: one vegetation and one roof class, before / after
    plt.figure(figsize=(8, 4.5))
    for c, name in [(19, "Healthy grass"), (1, "Orange tile")]:
        m = Xtr_raw[ytr == c].mean(axis=0) if (ytr == c).any() else None
        if m is None:
            continue
        r = m * 10000 @ W.T / 10000
        plt.plot(wv, m, ".", ms=2, label=f"{name}: Toulouse, 310 bands")
        plt.plot(centres[covered], r[covered], "x", ms=3, label=f"{name}: as EnMAP, {covered.sum()} bands")
    for lo_hi in report["enmap_bands_missing"]:
        lo, hi = [float(v) for v in lo_hi.split(" nm")[0].split("-")]
        plt.axvspan(lo, hi, color="0.85")
    plt.xlabel("wavelength (nm)")
    plt.ylabel("reflectance")
    plt.title("Toulouse spectra converted to EnMAP bands (grey: EnMAP bands with no data)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "band_coverage.png"), dpi=150)

    # ---- 4. Forward pass ----------------------------------------------------------
    def embed(m, X):
        outs = []
        for i in range(0, len(X), 256):
            outs.append(m.embed(to_model_input(X[i:i + 256])))
        return torch.cat(outs).numpy()
    t0 = time.time()
    Etr, Ete = embed(model, Xtr_raw), embed(model, Xte_raw)
    sec = (time.time() - t0) / (len(Etr) + len(Ete)) * 1000
    finite = bool(np.isfinite(Etr).all() and np.isfinite(Ete).all())
    En = Ete / np.linalg.norm(Ete, axis=1, keepdims=True)
    pairs = rng.integers(0, len(En), (2000, 2))
    cos = float(np.mean(np.sum(En[pairs[:, 0]] * En[pairs[:, 1]], axis=1)))
    # spread: how far pixels lie from the average embedding, relative to the average's size
    spread = float(np.linalg.norm(Ete - Ete.mean(0), axis=1).mean() / (np.linalg.norm(Ete.mean(0)) + 1e-12))
    collapsed = spread < 0.01
    report.update(embedding_dim=int(Ete.shape[1]), finite=finite, mean_cosine_random_pairs=cos,
                  spread=spread, ms_per_1000_pixels=round(sec, 1))
    print(f"\n[forward] embedding size {Ete.shape[1]}, all finite: {finite}, "
          f"{sec:.1f} s per 1,000 pixels on this computer")
    print(f"          spread between pixels: {spread:.3f} "
          f"({'looks collapsed' if collapsed else 'embeddings differ between pixels: OK'}); "
          f"mean cosine of random pairs: {cos:.3f}")

    # ---- 5. Usefulness preview ----------------------------------------------------
    rand_model = MODELS[args.backbone]().eval()
    Rtr, Rte = embed(rand_model, Xtr_raw), embed(rand_model, Xte_raw)
    def probe(A, B):
        sc = StandardScaler().fit(A)
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(A), ytr)
        return float(f1_score(yte, clf.predict(sc.transform(B)), average="macro"))
    scores = {"raw spectra (310 bands)": probe(Xtr_raw, Xte_raw),
              f"SpectralEarth {NAMES[args.backbone]} ({args.ckpt})": probe(Etr, Ete),
              f"same {NAMES[args.backbone]}, random weights": probe(Rtr, Rte)}
    report["macro_f1_preview"] = scores
    print(f"\n[preview] linear classifier, {args.n_train} labels per class, macro-F1 on test pixels:")
    for k, v in scores.items():
        print(f"          {k:<36} {v:.3f}")

    with open(os.path.join(args.out, "sensor_fit.json"), "w") as f:
        json.dump(report, f, indent=2)
    ok = loaded_ok and finite and not collapsed
    print(f"\nC3 check 1 (model accepts Toulouse input): {'PASSED' if ok else 'NOT PASSED'}")
    print(f"Outputs written to {args.out}/")


if __name__ == "__main__":
    main()
