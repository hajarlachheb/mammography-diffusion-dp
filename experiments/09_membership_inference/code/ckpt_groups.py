#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 0be37ee3c4eb433218f3955506e0005e7280d887de5bb2a8946eae48ad6f2136
"""Per-group membership risk (Grzegorz's suggestion) from the checkpoint study.
Offline LiRA scores as in ckpt_score.py, then MIA AUROC restricted to a subgroup (members and non-members of the group).
Groups (fixed per backbone, same patches for every configuration):
  malignant / benign  : pool label
  atypical            : top 20% of pool patches by mean cosine distance to their 10 nearest pool neighbours (frozen features)
  hard                : top 20% of pool patches by lowest mean OUT margin of the non-private Real shadows at epoch 300
                        (patches models get wrong when not trained on them)
  typical             : the remaining 80% by the atypical score
Output: ckpt_study/CKPT_GROUPS_SUMMARY.csv and a printed table (means over target seeds 42-44)."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata
M = Path(sys.argv[1]); C = M / (sys.argv[2] if len(sys.argv) > 2 else 'ckpt_study')

def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def phi(z, y):
    i = np.arange(len(y)); return z[..., i, y] - z[..., i, 1 - y]

def shadows(bb, eps, st):
    S = [np.load(f) for f in sorted((C / 'shadows').glob(f'{bb}_eps{eps}_{st}_shadow*.npz'))]
    return S

rows = []
for bb in ('swin', 'dino'):
    f = torch.load(M / 'lira' / f'features_{bb}.pt', map_location='cpu', weights_only=False)
    X = torch.nn.functional.normalize(f['pool_X'][:, 0].float(), dim=1)
    D = 1 - X @ X.T; D.fill_diagonal_(np.inf)
    atyp = torch.topk(D, 10, largest=False).values.mean(1).numpy()
    y = f['pool_y'].numpy().astype(int); N = len(y)
    S = shadows(bb, 'inf', 'Real')
    PH = np.stack([phi(s['logits_pool'][-1].astype(float), y) for s in S]); IN = np.stack([s['in_mask'] for s in S])
    out_mu = (PH * ~IN).sum(0) / (~IN).sum(0)
    G = {'all': np.ones(N, bool), 'malignant': y == 0, 'benign': y == 1,
         'atypical': atyp >= np.quantile(atyp, 0.8), 'typical': atyp < np.quantile(atyp, 0.8),
         'hard': out_mu <= np.quantile(out_mu, 0.2)}
    for eps in ('inf', '6', '1', '0.1'):
        for st in ('Real', 'Mixed', 'Pretrain'):
            S = shadows(bb, eps, st)
            tg = sorted((C / 'targets').glob(f'{bb}_eps{eps}_{st}_target*.npz'))
            if len(S) < 16 or len(tg) < 3: continue
            PH = np.stack([phi(s['logits_pool'].astype(float), y) for s in S]); IN = np.stack([s['in_mask'] for s in S])[:, None, :]
            mu = (PH * ~IN).sum(0) / (~IN).sum(0)
            sd = np.array([np.std((PH[:, e] - mu[e])[~IN[:, 0]]) for e in range(PH.shape[1])])
            for t in tg:
                T = np.load(t); mem = T['in_mask'].astype(int); pt = phi(T['logits_pool'].astype(float), y)
                for e, ep in enumerate(T['epochs']):
                    off = (pt[e] - mu[e]) / sd[e]
                    for g, m in G.items():
                        rows.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'epoch': int(ep), 'group': g,
                                     'n_members': int(mem[m].sum()), 'n_nonmembers': int((1 - mem[m]).sum()), 'mia_auroc': auroc(off[m], mem[m])})
agg = defaultdict(list)
for r in rows: agg[(r['backbone'], r['epsilon'], r['strategy'], r['epoch'], r['group'])].append(r)
out = []
for k, rs in agg.items():
    v = np.array([r['mia_auroc'] for r in rs])
    out.append(dict(zip(('backbone', 'epsilon', 'strategy', 'epoch', 'group'), k), n_members=rs[0]['n_members'],
                    n_nonmembers=rs[0]['n_nonmembers'], mia_auroc_mean=float(v.mean()), mia_auroc_sd=float(v.std(ddof=1))))
with open(C / 'CKPT_GROUPS_SUMMARY.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
GR = ('all', 'malignant', 'benign', 'typical', 'atypical', 'hard')
look = {(o['backbone'], o['epsilon'], o['strategy'], o['epoch'], o['group']): o for o in out}
print('n non-members per group:', {g: look[('dino', 'inf', 'Real', 300, g)]['n_nonmembers'] for g in GR})
print(f"{'':4s} {'eps':>3s} {'strategy':8s} {'ep':>3s} " + ' '.join(f'{g:>9s}' for g in GR))
for bb in ('swin', 'dino'):
    for eps in ('inf', '6', '1', '0.1'):
        for st in ('Real', 'Mixed', 'Pretrain'):
            for ep in (15, 300):
                if (bb, eps, st, ep, 'all') in look:
                    print(f'{bb:4s} {eps:>3s} {st:8s} {ep:3d} ' + ' '.join(f"{look[(bb, eps, st, ep, g)]['mia_auroc_mean']:9.3f}" for g in GR))
