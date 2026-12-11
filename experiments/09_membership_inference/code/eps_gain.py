#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: b17a18ccd05ae0f8665631754f24f6a0429e45edeaefce8b73c9912f444b3e26
"""AUROC gain from eps=1 to eps=6 per strategy, paired by seed (42-44) and by bootstrap resample of test patients
(same cluster stream as item11_multiplicity.py, B=10000). Also the unpaired seed-mean contrast with all ten eps=1 seeds."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
from pathlib import Path
import numpy as np
SRC = Path('$MDP_WORKSPACE/analysis/reviewer2_20261126/scripts/r2_analyze.py')
src = SRC.read_text(); src = src[:src.index('# ------------------------------------------------------------------ item 6')]
g = {'__name__': 'r2lib', '__file__': str(SRC)}; exec(compile(src, 'r2_analyze.py[lib]', 'exec'), g)
dirs, preds, patient_of, auroc = g['dirs'], g['preds'], g['patient_of'], g['fast_auroc']
B = 10000
for ds in ['cbis_ddsm', 'bcdr']:
    spec = []
    for bb in ['swin', 'dino']:
        for st in ['Real', 'Mixed', 'Pretrain']:
            A6 = dirs(bb, st, 6, list(range(42, 52))); A1 = dirs(bb, st, 1, list(range(42, 52)))
            spec.append((bb, st, A6, A1))
    bb0, st0, A6, A1 = spec[0]; s0 = sorted(A6)[0]
    keys = sorted(preds(str(A6[s0]), bb0, ds)); y = np.array([preds(str(A6[s0]), bb0, ds)[k][0] for k in keys])
    arr = {}
    for bb, st, A6, A1 in spec:
        for e, D in ((6, A6), (1, A1)):
            for s in D:
                P = preds(str(D[s]), bb, ds); assert [P[k][0] for k in keys] == y.tolist()
                arr[(bb, st, e, s)] = np.array([P[k][1] for k in keys])
    pats = np.array([patient_of(k) for k in keys]); up = np.unique(pats); grp = {p: np.where(pats == p)[0] for p in up}
    def stat(idx):
        out = []
        for bb, st, A6, A1 in spec:
            pair = [s for s in A6 if s in A1]
            a6 = {s: auroc(y[idx], arr[(bb, st, 6, s)][idx]) for s in A6}; a1 = {s: auroc(y[idx], arr[(bb, st, 1, s)][idx]) for s in A1}
            out += [np.mean([a6[s] - a1[s] for s in pair]), np.mean(list(a6.values())) - np.mean(list(a1.values()))]
        return np.array(out)
    pt = stat(np.arange(len(keys))); rng = np.random.default_rng(20261109); bs = []
    for it in range(B):
        idx = np.concatenate([grp[p] for p in rng.choice(up, len(up), replace=True)])
        if y[idx].min() == y[idx].max(): continue
        bs.append(stat(idx))
    bs = np.asarray(bs)
    print(f'== {ds}  (B_valid={len(bs)})')
    for i, (bb, st, A6, A1) in enumerate(spec):
        pair = [s for s in A6 if s in A1]
        for j, lab in ((2 * i, f'paired seeds {pair}'), (2 * i + 1, f'all seeds eps6 n={len(A6)} eps1 n={len(A1)}')):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5]); p = max(min(1, 2 * min((bs[:, j] <= 0).mean(), (bs[:, j] >= 0).mean())), 1 / len(bs))
            print(f'  {bb:4s} {st:8s} eps6-eps1 {pt[j]:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.4f}   {lab}')
