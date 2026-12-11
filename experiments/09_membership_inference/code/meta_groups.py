#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: d825a657430fc076a1cc1178dd72197fe13ca335e9bd37fa110ffb59579a1b31
"""Membership risk by clinical metadata group (Grzegorz): offline LiRA scores of the checkpoint study (as ckpt_groups.py),
MIA AUROC within each group. Groups fixed before looking at results, rare categories merged (see GROUPS).
For every configuration and epoch: seed-mean AUROC per group (CSV). For the key configurations: 95% bootstrap interval
of the group AUROC and of (group minus rest), resampling patches within members and non-members (B=2000, seed-mean
statistic). Output: meta/META_GROUPS_SUMMARY.csv, meta/META_GROUPS_KEY.csv, printed tables."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
M = Path(sys.argv[1]); C = M / 'ckpt_study'; OUT = M / 'meta'
MD = list(csv.DictReader(open(OUT / 'POOL_METADATA.csv')))


def has(a, keys): return np.array([any(k in r[a] for k in keys) and r[a] != 'AMBIGUOUS' for r in MD])
def isin(a, vals): return np.array([r[a] in vals for r in MD])


GROUPS = {
    'density fatty (1-2)': isin('breast_density', {'1', '2'}), 'density dense (3-4)': isin('breast_density', {'3', '4'}),
    'subtle (1-3)': isin('subtlety', {'1', '2', '3'}), 'obvious (4-5)': isin('subtlety', {'4', '5'}),
    'margin circumscribed': isin('mass margins', {'CIRCUMSCRIBED'}), 'margin ill-defined': isin('mass margins', {'ILL_DEFINED'}),
    'margin spiculated': has('mass margins', ['SPICULATED']), 'margin obscured': isin('mass margins', {'OBSCURED'}),
    'shape oval/round': isin('mass shape', {'OVAL', 'ROUND', 'ROUND-OVAL'}), 'shape irregular': has('mass shape', ['IRREGULAR']) & ~has('mass shape', ['LOBULATED']),
    'shape lobulated': isin('mass shape', {'LOBULATED'}),
    'BI-RADS 0': isin('assessment', {'0'}), 'BI-RADS 2-3': isin('assessment', {'2', '3'}), 'BI-RADS 4': isin('assessment', {'4'}), 'BI-RADS 5': isin('assessment', {'5'}),
    'benign': has('pathology', ['BENIGN']), 'malignant': isin('pathology', {'MALIGNANT'}),
}
KEY = [('inf', 'Real', 15), ('inf', 'Real', 300), ('inf', 'Pretrain', 15), ('1', 'Pretrain', 300), ('0.1', 'Pretrain', 300), ('6', 'Pretrain', 300)]


def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def phi(z, y):
    i = np.arange(len(y)); return z[..., i, y] - z[..., i, 1 - y]


summ, key = [], []
for bb in ('swin', 'dino'):
    for eps in ('inf', '6', '1', '0.1'):
        for st in ('Real', 'Mixed', 'Pretrain'):
            S = [np.load(f) for f in sorted((C / 'shadows').glob(f'{bb}_eps{eps}_{st}_shadow*.npz'))]
            T = [np.load(f) for f in sorted((C / 'targets').glob(f'{bb}_eps{eps}_{st}_target*.npz'))]
            if len(S) < 16 or len(T) < 3: continue
            y = S[0]['pool_y'].astype(int)
            PH = np.stack([phi(s['logits_pool'].astype(float), y) for s in S]); IN = np.stack([s['in_mask'] for s in S])[:, None, :]
            mu = (PH * ~IN).sum(0) / (~IN).sum(0)
            sd = np.array([np.std((PH[:, e] - mu[e])[~IN[:, 0]]) for e in range(PH.shape[1])])
            mem = T[0]['in_mask'].astype(int); assert all((t['in_mask'] == T[0]['in_mask']).all() for t in T)
            assert (mem == np.array([int(r['member']) for r in MD])).all()
            for e, ep in enumerate(T[0]['epochs']):
                OFF = np.stack([(phi(t['logits_pool'][e].astype(float), y) - mu[e]) / sd[e] for t in T])  # seeds x N
                for g, m in GROUPS.items():
                    summ.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'epoch': int(ep), 'group': g,
                                 'n_members': int(mem[m].sum()), 'n_nonmembers': int((1 - mem[m]).sum()),
                                 'mia_auroc_mean': float(np.mean([auroc(o[m], mem[m]) for o in OFF]))})
                if (eps, st, int(ep)) in KEY:
                    rng = np.random.default_rng(20261211); B = 2000
                    allv = np.mean([auroc(o, mem) for o in OFF])
                    for g, m in GROUPS.items():
                        gi_m, gi_n = np.where(m & (mem == 1))[0], np.where(m & (mem == 0))[0]
                        ri_m, ri_n = np.where(~m & (mem == 1))[0], np.where(~m & (mem == 0))[0]
                        pt_g = np.mean([auroc(o[m], mem[m]) for o in OFF]); pt_r = np.mean([auroc(o[~m], mem[~m]) for o in OFF])
                        bg, bd = [], []
                        for _ in range(B):
                            a = np.concatenate([rng.choice(gi_m, len(gi_m)), rng.choice(gi_n, len(gi_n))])
                            b = np.concatenate([rng.choice(ri_m, len(ri_m)), rng.choice(ri_n, len(ri_n))])
                            vg = np.mean([auroc(o[a], mem[a]) for o in OFF]); vr = np.mean([auroc(o[b], mem[b]) for o in OFF])
                            bg.append(vg); bd.append(vg - vr)
                        lo, hi = np.percentile(bg, [2.5, 97.5]); dlo, dhi = np.percentile(bd, [2.5, 97.5])
                        p = min(1, 2 * min(np.mean(np.array(bd) <= 0), np.mean(np.array(bd) >= 0)))
                        key.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'epoch': int(ep), 'group': g,
                                    'n_nonmembers': len(gi_n), 'mia_all': round(allv, 4), 'mia_group': round(pt_g, 4),
                                    'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4), 'group_minus_rest': round(pt_g - pt_r, 4),
                                    'diff_lo': round(dlo, 4), 'diff_hi': round(dhi, 4), 'p_raw': round(max(p, 1 / B), 4)})
for name, rs in (('META_GROUPS_SUMMARY.csv', summ), ('META_GROUPS_KEY.csv', key)):
    with open(OUT / name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rs[0])); w.writeheader(); w.writerows(rs)
# Holm within each key configuration (17 groups)
for k in sorted({(r['backbone'], r['epsilon'], r['strategy'], r['epoch']) for r in key}):
    rs = [r for r in key if (r['backbone'], r['epsilon'], r['strategy'], r['epoch']) == k]
    o = np.argsort([r['p_raw'] for r in rs]); run = 0
    for rank, i in enumerate(o): run = max(run, min(1, (len(rs) - rank) * rs[i]['p_raw'])); rs[i]['p_holm'] = round(run, 4)
    print(f"\n== {k[0]} eps={k[1]} {k[2]} epoch {k[3]}   all patches {rs[0]['mia_all']:.3f}")
    for r in rs:
        flag = ' *' if r['p_holm'] < 0.05 else ''
        print(f"  {r['group']:22s} nm={r['n_nonmembers']:3d}  {r['mia_group']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}]  vs rest {r['group_minus_rest']:+.3f} [{r['diff_lo']:+.3f},{r['diff_hi']:+.3f}] p={r['p_raw']:.3f} pH={r['p_holm']:.3f}{flag}")
with open(OUT / 'META_GROUPS_KEY.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(key[0])); w.writeheader(); w.writerows(key)
