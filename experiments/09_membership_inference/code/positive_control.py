#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 67eea78407b89dfaf970a541007bc7f2c5c3c0635fd803c56513b948ff2957da
"""Positive control for the MIA pipeline: non-private heads trained so they memorise, attacked with the same code.
Recipes (all non-private, lr 1e-2, AdamW, batch 128, 300 epochs, no checkpoint selection -> last epoch):
  paper_last : paper recipe (label smoothing 0.1, flip augmentation, wd 1e-8) but the last epoch instead of the
               validation-selected one  -> isolates the effect of early checkpoint selection
  overfit    : no label smoothing, no augmentation (variant 0 only), wd 0 -> a head that memorises
Targets: 3 seeds trained on the 1,104 training patches. Shadows: 16 per recipe on random halves of the 1,296-patch pool
(same halves as the main LiRA run). Attack: offline / online LiRA (as lira_score.py) and the loss attack.
Members = 1,104 training patches, non-members = 192 validation patches."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import norm, rankdata
M = Path(sys.argv[1]); L = M / 'lira'; OUT = M / 'positive_control'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(8)

def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def tpr_at(s, y, f=0.01):
    thr = np.sort(s[y == 0])[::-1][int(np.floor(f * (y == 0).sum()))] if (y == 0).sum() else np.inf
    return float((s[y == 1] > thr).mean())

def train(X, y, recipe, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    D = X.shape[-1]; h = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1 if recipe == 'paper_last' else 0.0)
    opt = torch.optim.AdamW(h.parameters(), lr=1e-2, weight_decay=1e-8 if recipe == 'paper_last' else 0.0)
    n = len(y)
    for ep in range(300):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            v = torch.randint(4, (len(b),)) if recipe == 'paper_last' else torch.zeros(len(b), dtype=torch.long)
            xb = X[b, v]
            opt.zero_grad(); crit(h(xb), y[b]).backward(); opt.step()
    h.eval(); return h

def phi(z, y):
    z = z.numpy().astype(float); i = np.arange(len(y)); return z[i, y] - z[i, 1 - y]

res = {}
for bb in ('dino', 'swin'):
    f = torch.load(L / f'features_{bb}.pt', map_location='cpu', weights_only=False)
    PX, Py = f['pool_X'], f['pool_y']; member = f['pool_member'].numpy(); y = Py.numpy().astype(int); N0 = len(Py)
    for recipe in ('paper_last', 'overfit'):
        PH, IN = [], []
        for K in range(16):
            perm = np.random.default_rng(10_000 + K).permutation(N0); m = np.zeros(N0, bool); m[perm[:N0 // 2]] = True
            h = train(PX[m], Py[m], recipe, 1000 + K)
            with torch.no_grad(): PH.append(phi(h(PX[:, 0]), y))
            IN.append(m)
        PH, IN = np.stack(PH), np.stack(IN)
        cin, cout = IN.sum(0), (~IN).sum(0)
        mu_in = (PH * IN).sum(0) / np.maximum(cin, 1); mu_out = (PH * ~IN).sum(0) / np.maximum(cout, 1)
        s_in = np.std((PH - mu_in)[IN]); s_out = np.std((PH - mu_out)[~IN])
        rows = []
        for seed in (42, 43, 44):
            h = train(PX[member], Py[member], recipe, seed)
            with torch.no_grad():
                z = h(PX[:, 0]); ce = nn.functional.cross_entropy(z, Py, reduction='none').numpy()
                acc_tr = float((z[member].argmax(1) == Py[member]).float().mean()); acc_va = float((z[~member].argmax(1) == Py[~member]).float().mean())
            pt = phi(z, y); lab = member.astype(int)
            off = (pt - mu_out) / s_out; on = norm.logpdf(pt, mu_in, s_in) - norm.logpdf(pt, mu_out, s_out)
            rows.append({'seed': seed, 'train_acc': acc_tr, 'val_acc': acc_va, 'loss_member': float(ce[member].mean()),
                         'loss_val': float(ce[~member].mean()), 'lira_offline_auroc': auroc(off, lab), 'lira_online_auroc': auroc(on, lab),
                         'loss_attack_auroc': auroc(-ce, lab), 'lira_offline_tpr@1%': tpr_at(off, lab)})
        res[f'{bb}/{recipe}'] = rows
        a = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != 'seed'}
        print(bb, recipe, a, flush=True)
json.dump(res, open(OUT / 'POSITIVE_CONTROL.json', 'w'), indent=1)
