"""C5 – pool-based active learning on Toulouse pixels with four baselines.

Also runs our method (C6, --method scc; see select_scc).
One run = one split x one initialisation x one selection method:
  seed set: --seed-per-class random pool pixels per class
  each round: retrain the ViT-S from its starting weights on all labelled pixels,
              score the full test set, then select --batch new pool pixels
  methods: random | entropy | badge | probcover
    entropy    highest predictive entropy
    badge      k-means++ on gradient embeddings (Ash et al., 2020)
    probcover  max coverage of delta-balls in SpectralEarth DINO feature space
               (Yehuda et al., 2022); delta from the 95%-purity rule
Selection only ever sees pool pixels (a random --candidates subsample per round);
the script stops if a selected pixel is not in the pool.

Output (in --out): <tag>.csv  one row per round (labels, macro-F1, OA, times)
                   <tag>_selected.npz  pixel indices picked in each round
Trial on your computer:
  python scripts/c5_active_learning.py --root data/toulouse --split 2 --init pretrained \
      --method badge --trial
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ToulousePixels, Classifier, load_backbone, train, predict, N_CLASSES  # noqa: E402


# ---------------------------------------------------------------------------- selection
def select_entropy(P, b):
    ent = -(P * torch.log(P.clamp_min(1e-12))).sum(1)
    return torch.topk(ent, b).indices.numpy()


def select_badge(P, H, b, rng, dev):
    """k-means++ seeding on gradient embeddings g_i = (p_i - onehot(argmax p_i)) (x) h_i,
    using g_i.g_j = (q_i.q_j)(h_i.h_j) so the 12,288-d vectors are never built."""
    Q = P.clone()
    Q[torch.arange(len(P)), P.argmax(1)] -= 1.0
    Q, H = Q.to(dev), H.to(dev)
    sq = (Q * Q).sum(1) * (H * H).sum(1)                  # |g_i|^2
    first = int(torch.argmax(sq))
    chosen = [first]
    d2 = sq + sq[first] - 2 * (Q @ Q[first]) * (H @ H[first])
    for _ in range(b - 1):
        d2 = d2.clamp_min(0)
        d2[chosen] = 0
        probs = (d2 / d2.sum()).cpu().numpy().astype(np.float64)
        probs /= probs.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        chosen.append(nxt)
        d2 = torch.minimum(d2, sq + sq[nxt] - 2 * (Q @ Q[nxt]) * (H @ H[nxt]))
    return np.array(chosen)


def probcover_delta(E, n_classes, rng, purity=0.95):
    """Largest radius delta whose balls are >= 95% pure w.r.t. k-means clusters (ProbCover)."""
    sub = E[rng.choice(len(E), min(5000, len(E)), replace=False)]
    lab = KMeans(n_clusters=n_classes, n_init=3, random_state=0).fit_predict(sub.numpy())
    D = torch.cdist(sub, sub)
    lab = torch.from_numpy(lab)
    diff = lab[:, None] != lab[None, :]
    iu = torch.triu_indices(len(sub), len(sub), 1)
    pick = torch.from_numpy(rng.choice(iu.shape[1], min(200000, iu.shape[1]), replace=False))
    dsample = D[iu[0, pick], iu[1, pick]]
    best = None
    for q in np.linspace(0.005, 0.2, 40):
        delta = float(torch.quantile(dsample, q))
        pure = ~((D <= delta) & diff).any(1)
        if pure.float().mean() >= purity:
            best = delta
        else:
            break
    return best if best is not None else float(torch.quantile(dsample, 0.005))


def select_probcover(E_cand, E_lab, delta, b, dev):
    """Greedy max coverage: pick the candidate whose delta-ball covers most uncovered candidates."""
    Ec, El = E_cand.to(dev), E_lab.to(dev)
    A = torch.cdist(Ec, Ec) <= delta                      # (n, n) ball membership
    covered = torch.zeros(len(Ec), dtype=torch.bool, device=dev)
    if len(El):
        for i in range(0, len(Ec), 4096):
            covered[i:i + 4096] = (torch.cdist(Ec[i:i + 4096], El) <= delta).any(1)
    chosen = []
    for _ in range(b):
        gain = (A & ~covered[None, :]).sum(1)
        if chosen:
            gain[chosen] = -1
        nxt = int(torch.argmax(gain))
        chosen.append(nxt)
        covered |= A[nxt]
    return np.array(chosen)


def select_scc(P, Zc, Gc, Zl, Gl, b, sigma_z, sigma_g, alpha, beta, gamma, dev):
    """Our method (C6), greedy. For candidate x:
        score(x) = alpha*u(x) + beta*dcov(x) - gamma*r(x)
      u     predictive entropy / log(C)                                   (0..1)
      dcov  facility-location gain in embedding space, Gaussian kernel
            k(z,z') = exp(-|z-z'|^2 / 2 sigma_z^2); scaled by the best gain (0..1)
      r     max over labelled + already picked s of
            exp(-|g_x-g_s|^2 / 2 sigma_g^2) * k(z_x, z_s)                 (0..1)
            = high only if x is close to s on the map AND spectrally similar.
    Coverage and redundancy are updated after every pick."""
    n = len(Zc)
    u = (-(P * torch.log(P.clamp_min(1e-12))).sum(1) / np.log(P.shape[1])).to(dev)
    Zc, Gc, Zl, Gl = Zc.to(dev), Gc.to(dev), Zl.to(dev), Gl.to(dev)
    kz = lambda A, B: torch.exp(-torch.cdist(A, B).pow(2) / (2 * sigma_z ** 2))
    kg = lambda A, B: torch.exp(-torch.cdist(A, B).pow(2) / (2 * sigma_g ** 2))
    K = kz(Zc, Zc)                                       # (n, n) candidate similarity
    cur = torch.zeros(n, device=dev)                     # current coverage of each candidate
    red = torch.zeros(n, device=dev)                     # current redundancy of each candidate
    for i in range(0, len(Zl), 2048):                    # start from the labelled set
        Kl = kz(Zc, Zl[i:i + 2048])
        cur = torch.maximum(cur, Kl.max(1).values)
        red = torch.maximum(red, (Kl * kg(Gc, Gl[i:i + 2048])).max(1).values)
    chosen = []
    taken = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(b):
        gain = (K - cur[None, :]).clamp_min(0).sum(1)    # coverage gain of each candidate
        gain = gain / gain.max().clamp_min(1e-12)
        score = alpha * u + beta * gain - gamma * red
        score[taken] = -float("inf")
        nxt = int(torch.argmax(score))
        chosen.append(nxt)
        taken[nxt] = True
        cur = torch.maximum(cur, K[nxt])
        red = torch.maximum(red, K[nxt] * kg(Gc, Gc[nxt:nxt + 1])[:, 0])
    return np.array(chosen)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/toulouse")
    ap.add_argument("--cache", default="data/spectralearth")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--split", type=int, required=True)
    ap.add_argument("--init", choices=["pretrained", "scratch"], required=True)
    ap.add_argument("--method", choices=["random", "entropy", "badge", "probcover", "scc"], required=True)
    ap.add_argument("--ckpt", default="dino")
    ap.add_argument("--seed-per-class", type=int, default=10)
    ap.add_argument("--batch", type=int, default=100, help="pixels labelled per round")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--candidates", type=int, default=20000, help="pool pixels scored per round")
    ap.add_argument("--steps", type=int, default=300, help="training steps per round")
    ap.add_argument("--train-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 pretrained, 3e-4 scratch")
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trial", action="store_true", help="tiny CPU run to check the code")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/c5")
    # our method (scc) only
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of uncertainty")
    ap.add_argument("--beta", type=float, default=1.0, help="weight of coverage gain")
    ap.add_argument("--gamma", type=float, default=1.0, help="weight of spatial-spectral redundancy")
    ap.add_argument("--sigma-g", type=float, default=20.0, help="spatial kernel width in metres")
    ap.add_argument("--space", choices=["dino", "raw"], default="dino",
                    help="embedding for coverage: frozen SpectralEarth DINO features or the spectra themselves")
    ap.add_argument("--coords", default="splits/toulouse_coords.npz")
    a = ap.parse_args()
    if a.trial:
        a.rounds, a.steps, a.candidates, a.batch, a.seed_per_class = 2, 5, 500, 20, 2
    lr = a.lr or (1e-4 if a.init == "pretrained" else 3e-4)
    os.makedirs(a.out, exist_ok=True)
    name = a.method
    if a.method == "scc":
        name = f"scc_{a.space}_a{a.alpha:g}_b{a.beta:g}_g{a.gamma:g}_sg{a.sigma_g:g}"
    tag = f"split{a.split}_{a.init}_{name}_seed{a.seed}"
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    print(f"[{tag}] lr {lr}, {a.rounds} rounds x {a.batch}, {a.steps} steps/round, device {dev}", flush=True)

    data = ToulousePixels(a.root, a.cache, a.splits_dir, a.split, subset=3000 if a.trial else None)
    pool, test, val = data.sets["pool"], data.sets["test"], data.sets["val"]
    pool_set = set(pool.tolist())
    X_test, y_test = data.x(test), data.labels[test] - 1
    X_val, y_val = data.x(val), data.labels[val] - 1

    # seed set: random pixels per class from the pool
    labelled = []
    for c in range(1, N_CLASSES + 1):
        cand = pool[data.labels[pool] == c]
        labelled += rng.choice(cand, min(a.seed_per_class, len(cand)), replace=False).tolist()
    labelled = np.array(labelled)
    seed_set = labelled.copy()

    # fixed SpectralEarth embeddings for ProbCover (frozen DINO backbone, no head training)
    if a.method in ("probcover", "scc"):
        frozen = Classifier(load_backbone("pretrained", a.cache, a.ckpt)).to(dev)
        if a.method == "scc" and a.space == "raw":
            E_pool = data.x(pool)
        else:
            _, E_pool = predict(frozen, data.x(pool), a.patch, dev, feats=True)
        E_pool = torch.nn.functional.normalize(E_pool, dim=1)
        pos_in_pool = {int(i): j for j, i in enumerate(pool)}
        del frozen
        if a.method == "probcover":
            delta = probcover_delta(E_pool, N_CLASSES, rng)
            print(f"  ProbCover radius delta = {delta:.4f}", flush=True)
        else:
            sub = E_pool[rng.choice(len(E_pool), min(3000, len(E_pool)), replace=False)]
            sigma_z = float(torch.cdist(sub, sub).median())          # median heuristic
            cz = np.load(a.coords)
            G_pool = torch.from_numpy(np.c_[cz["x"][pool], cz["y"][pool]].astype(np.float64))
            G_pool = (G_pool - G_pool.mean(0)).float()                # metres, centred (float32-safe)
            print(f"  SCC: space {a.space}, sigma_z {sigma_z:.4f}, sigma_g {a.sigma_g} m, "
                  f"alpha {a.alpha}, beta {a.beta}, gamma {a.gamma}", flush=True)

    picks = {}
    with open(os.path.join(a.out, f"{tag}.csv"), "w", newline="") as fcsv:
        wr = csv.DictWriter(fcsv, fieldnames=["method", "init", "split", "seed", "round", "n_labels",
                                              "macro_f1", "oa", "val_f1", "train_s", "eval_s", "query_s"])
        wr.writeheader()
        for r in range(a.rounds + 1):
            # ---- train from the starting weights on all labelled pixels
            t0 = time.time()
            model = Classifier(load_backbone(a.init, a.cache, a.ckpt)).to(dev)
            train(model, data.x(labelled), data.y(labelled), a.steps, lr, a.train_batch, a.patch, dev, seed=a.seed + r)
            t_train = time.time() - t0
            # ---- evaluate on the full test set
            t0 = time.time()
            pred = predict(model, X_test, a.patch, dev).argmax(1).numpy()
            f1 = float(f1_score(y_test, pred, average="macro", labels=np.unique(y_test)))
            oa = float(accuracy_score(y_test, pred))
            pv = predict(model, X_val, a.patch, dev).argmax(1).numpy()    # small val set: for tuning C6
            vf1 = float(f1_score(y_val, pv, average="macro", labels=np.unique(y_val)))
            t_eval = time.time() - t0
            # ---- select the next batch (not after the last round)
            t_query = 0.0
            if r < a.rounds:
                t0 = time.time()
                unl = np.setdiff1d(pool, labelled, assume_unique=True)
                cand = rng.choice(unl, min(a.candidates, len(unl)), replace=False)
                if a.method == "random":
                    new = rng.choice(unl, a.batch, replace=False)
                elif a.method == "entropy":
                    new = cand[select_entropy(predict(model, data.x(cand), a.patch, dev), a.batch)]
                elif a.method == "badge":
                    P, H = predict(model, data.x(cand), a.patch, dev, feats=True)
                    new = cand[select_badge(P, H, a.batch, rng, dev)]
                elif a.method == "scc":
                    ic = [pos_in_pool[int(i)] for i in cand]
                    il = [pos_in_pool[int(i)] for i in labelled]
                    P = predict(model, data.x(cand), a.patch, dev)
                    new = cand[select_scc(P, E_pool[ic], G_pool[ic], E_pool[il], G_pool[il], a.batch,
                                          sigma_z, a.sigma_g, a.alpha, a.beta, a.gamma, dev)]
                else:
                    Ec = E_pool[[pos_in_pool[int(i)] for i in cand]]
                    El = E_pool[[pos_in_pool[int(i)] for i in labelled]]
                    new = cand[select_probcover(Ec, El, delta, a.batch, dev)]
                t_query = time.time() - t0
                assert all(int(i) in pool_set for i in new), "selected pixel outside the query pool"
                assert len(np.intersect1d(new, labelled)) == 0, "selected an already labelled pixel"
                picks[f"round{r + 1}"] = new
            row = dict(method=a.method, init=a.init, split=a.split, seed=a.seed, round=r, n_labels=len(labelled),
                       macro_f1=round(f1, 4), oa=round(oa, 4), val_f1=round(vf1, 4), train_s=round(t_train, 1),
                       eval_s=round(t_eval, 1), query_s=round(t_query, 2))
            wr.writerow(row)
            fcsv.flush()
            print(f"  round {r:2d}  labels {len(labelled):5d}  macro-F1 {f1:.3f}  OA {oa:.3f}  val-F1 {vf1:.3f}  "
                  f"(train {t_train:.0f} s, eval {t_eval:.0f} s, query {t_query:.1f} s)", flush=True)
            if r < a.rounds:
                labelled = np.concatenate([labelled, new])
    np.savez_compressed(os.path.join(a.out, f"{tag}_selected.npz"), seed=seed_set, **picks)
    print(f"[{tag}] done: final macro-F1 {f1:.3f} with {len(labelled)} labels", flush=True)


if __name__ == "__main__":
    main()
