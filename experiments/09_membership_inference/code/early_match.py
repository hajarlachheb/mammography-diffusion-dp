#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 1fbde3de8fb9152d7741e6eac37e34cc6c0652906f0b1707d940e78f68ceeb22
"""Utility-matched comparison (Grzegorz): each private head at epoch 300 against the earliest non-private checkpoint of
the same strategy family with at least its CBIS-DDSM test AUROC. Non-private checkpoints: epochs 1-5 (ckpt_early) and
5, 15, 50, 100, 200, 300 (ckpt_study). Offline LiRA per epoch with shadows saved at that epoch, on all patches and on
the 'hard' group of ckpt_groups.py (defined from ckpt_study non-private Real shadows at epoch 300).
Output: ckpt_early/MATCHED.csv, ckpt_early/NONDP_EARLY_SUMMARY.csv and a printed table (means over seeds 42-44)."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
M = Path(sys.argv[1])

def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def phi(z, y):
    i = np.arange(len(y)); return z[..., i, y] - z[..., i, 1 - y]
def sm0(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e[..., 0] / e.sum(-1)

def curve(d, bb, eps, st, hard):
    """per epoch: mean CBIS AUROC, MIA all, MIA hard over target seeds"""
    C = M / d
    S = [np.load(f) for f in sorted((C / 'shadows').glob(f'{bb}_eps{eps}_{st}_shadow*.npz'))]
    T = [np.load(f) for f in sorted((C / 'targets').glob(f'{bb}_eps{eps}_{st}_target*.npz'))]
    if len(S) < 16 or len(T) < 3: return {}
    y = S[0]['pool_y'].astype(int)
    PH = np.stack([phi(s['logits_pool'].astype(float), y) for s in S]); IN = np.stack([s['in_mask'] for s in S])[:, None, :]
    mu = (PH * ~IN).sum(0) / (~IN).sum(0)
    sd = np.array([np.std((PH[:, e] - mu[e])[~IN[:, 0]]) for e in range(PH.shape[1])])
    out = {}
    for e, ep in enumerate(T[0]['epochs']):
        a, ma, mh = [], [], []
        for t in T:
            mem = t['in_mask'].astype(int); off = (phi(t['logits_pool'][e].astype(float), y) - mu[e]) / sd[e]
            a.append(auroc(sm0(t['logits_cbis'][e].astype(float)), (t['cbis_y'] == 0).astype(int)))
            ma.append(auroc(off, mem)); mh.append(auroc(off[hard], mem[hard]))
        out[int(ep)] = (np.mean(a), np.mean(ma), np.mean(mh))
    return out

rows, early = [], []
for bb in ('swin', 'dino'):
    S = [np.load(f) for f in sorted((M / 'ckpt_study' / 'shadows').glob(f'{bb}_epsinf_Real_shadow*.npz'))]
    y = S[0]['pool_y'].astype(int)
    PH = np.stack([phi(s['logits_pool'][-1].astype(float), y) for s in S]); IN = np.stack([s['in_mask'] for s in S])
    out_mu = (PH * ~IN).sum(0) / (~IN).sum(0); hard = out_mu <= np.quantile(out_mu, 0.2)
    ND = {}
    for st in ('Real', 'Mixed', 'Pretrain'):
        c = curve('ckpt_early', bb, 'inf', st, hard); c.update({k: v for k, v in curve('ckpt_study', bb, 'inf', st, hard).items() if k not in c})
        ND[st] = dict(sorted(c.items()))
        for ep, (a, ma, mh) in ND[st].items():
            early.append({'backbone': bb, 'strategy': st, 'epoch': ep, 'cbis_auroc': a, 'mia_all': ma, 'mia_hard': mh})
    for eps in ('6', '1', '0.1'):
        for st in ('Real', 'Mixed', 'Pretrain'):
            c = curve('ckpt_study', bb, eps, st, hard)
            if not c: continue
            a, ma, mh = c[300]
            for ref in ('Real', st):
                hit = [(ep, v) for ep, v in ND[ref].items() if v[0] >= a]
                r = {'backbone': bb, 'epsilon': eps, 'strategy': st, 'dp_cbis_auroc': a, 'dp_mia_all': ma, 'dp_mia_hard': mh, 'nondp_ref': ref}
                if hit:
                    ep, (na, nma, nmh) = hit[0]
                    r.update(nondp_epoch=ep, nondp_cbis_auroc=na, nondp_mia_all=nma, nondp_mia_hard=nmh)
                rows.append(r)
for name, rs in (('MATCHED.csv', rows), ('NONDP_EARLY_SUMMARY.csv', early)):
    with open(M / 'ckpt_early' / name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rs for k in r)), restval=''); w.writeheader(); w.writerows(rs)
print('non-DP curves (epoch: CBIS AUROC / MIA all / MIA hard)')
for e in early:
    if e['epoch'] <= 15: print(f"  {e['backbone']} {e['strategy']:8s} ep{e['epoch']:3d}  {e['cbis_auroc']:.3f} / {e['mia_all']:.3f} / {e['mia_hard']:.3f}")
print('matched: DP ep300 (AUROC / MIA all / MIA hard)  vs  earliest non-DP ref with >= AUROC')
for r in rows:
    s = f"ep{r['nondp_epoch']:3d} {r['nondp_cbis_auroc']:.3f} / {r['nondp_mia_all']:.3f} / {r['nondp_mia_hard']:.3f}" if 'nondp_epoch' in r else 'no non-DP checkpoint reaches it'
    print(f"  {r['backbone']} eps{r['epsilon']:>3s} {r['strategy']:8s} {r['dp_cbis_auroc']:.3f} / {r['dp_mia_all']:.3f} / {r['dp_mia_hard']:.3f}   vs non-DP {r['nondp_ref']:8s} {s}")
