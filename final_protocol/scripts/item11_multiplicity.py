#!/usr/bin/env python3
"""Item 11: Holm-adjusted p and Bonferroni intervals, AUROC, CBIS + BCDR, LR 1e-3, seeds 42-51 (common seeds per contrast).
F1 eps=0.1: Mixed-Real, Pretrain-Mixed (both backbones)                    K = 4 contrasts x 2 datasets = 8
F2 eps=1:   Mixed-Real, Pretrain-Real, Pretrain-Mixed (both backbones)      K = 12
F3 VinDr-Pretrain minus CC-NET-Pretrain (both backbones, eps 0.1 and 1)     K = 8
Bootstrap = accepted patient-group cluster stream (default_rng(20261109), same draws for every contrast of a dataset), B=10000.
p = two-sided percentile bootstrap p (floor 1/B_valid); Holm within family; Bonferroni percentile interval at 1-0.05/K.
Check: the first 1000 iterations reproduce the B=1000 95% CIs in results/CONTRASTS.csv."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import csv, json
from pathlib import Path
import numpy as np
SRC = Path(__file__).resolve().parent / 'r2_analyze.py'
src = SRC.read_text(); src = src[:src.index('# ------------------------------------------------------------------ item 6')]
g = {'__name__': 'r2lib', '__file__': str(SRC)}; exec(compile(src, 'r2_analyze.py[lib]', 'exec'), g)
dirs, preds, patient_of, auroc, OUT = g['dirs'], g['preds'], g['patient_of'], g['fast_auroc'], g['OUT']
S10 = list(range(42, 52)); B = int(os.environ.get('MULT_B', 10000)); RNG = 20261109

FAM = {'F1_eps0.1': [(bb, 0.1, a, b) for bb in ['swin', 'dino'] for a, b in [('Mixed', 'Real'), ('Pretrain', 'Mixed')]],
       'F2_eps1': [(bb, 1, a, b) for bb in ['swin', 'dino'] for a, b in [('Mixed', 'Real'), ('Pretrain', 'Real'), ('Pretrain', 'Mixed')]],
       'F3_VinDr_vs_CCNET': [(bb, eps, 'VinDrPre', 'Pretrain') for bb in ['swin', 'dino'] for eps in [0.1, 1]]}
NAME = {'Mixed': 'Mixed', 'Real': 'Real', 'Pretrain': 'Pretrain', 'VinDrPre': 'VinDr-Pretrain'}
stored = {}
for r in csv.DictReader(open(OUT / 'CONTRASTS.csv')):
    if r['metric'] == 'auroc' and r['bootstrap'] == 'patient' and r['item'] != 'item17':
        stored[(r['backbone'], r['contrast'], float(r['epsilon']), r['dataset'])] = r
LBL = {('Mixed', 'Real'): 'Mixed minus Real', ('Pretrain', 'Real'): 'Pretrain minus Real', ('Pretrain', 'Mixed'): 'Pretrain minus Mixed',
       ('VinDrPre', 'Pretrain'): 'VinDr Pretrain minus CC-NET Pretrain'}

rows, checks = [], []
for fam, cons in FAM.items():
    K = len(cons) * 2; famrows = []
    for ds in ['cbis_ddsm', 'bcdr']:
        spec = []
        for bb, eps, a, b in cons:
            A, Bd = dirs(bb, a, eps, S10), dirs(bb, b, eps, S10); seeds = [s for s in A if s in Bd]
            spec.append((bb, eps, a, b, seeds, A, Bd))
        keys = sorted(preds(str(spec[0][5][spec[0][4][0]]), spec[0][0], ds))
        y = np.array([preds(str(spec[0][5][spec[0][4][0]]), spec[0][0], ds)[k][0] for k in keys])
        arr = {}
        for bb, eps, a, b, seeds, A, Bd in spec:
            for arm, D in ((a, A), (b, Bd)):
                for s in seeds:
                    P = preds(str(D[s]), bb, ds); assert [P[k][0] for k in keys] == y.tolist()
                    arr[(bb, eps, arm, s)] = np.array([P[k][1] for k in keys])
        pats = np.array([patient_of(k) for k in keys]); up = np.unique(pats); grp = {p: np.where(pats == p)[0] for p in up}
        def stat(idx):
            cache = {}
            def au(k):
                if k not in cache: cache[k] = auroc(y[idx], arr[k][idx])
                return cache[k]
            return np.array([np.mean([au((bb, eps, a, s)) - au((bb, eps, b, s)) for s in seeds]) for bb, eps, a, b, seeds, _, _ in spec])
        point = stat(np.arange(len(keys)))
        rng = np.random.default_rng(RNG); bs, it_valid = [], []
        for it in range(B):
            idx = np.concatenate([grp[p] for p in rng.choice(up, len(up), replace=True)])
            if y[idx].min() == y[idx].max(): continue
            bs.append(stat(idx)); it_valid.append(it)
        bs = np.asarray(bs); it_valid = np.asarray(it_valid); b1k = bs[it_valid < 1000]
        for i, (bb, eps, a, b, seeds, _, _) in enumerate(spec):
            p = min(1.0, 2 * min((bs[:, i] <= 0).mean(), (bs[:, i] >= 0).mean())); p = max(p, 1 / len(bs))
            lo95, hi95 = np.percentile(b1k[:, i], [2.5, 97.5])
            lob, hib = np.percentile(bs[:, i], [100 * 0.05 / (2 * K), 100 * (1 - 0.05 / (2 * K))])
            st = stored.get((bb, LBL[(a, b)], float(eps), ds))
            if st: checks.append({'family': fam, 'backbone': bb, 'contrast': LBL[(a, b)], 'epsilon': eps, 'dataset': ds,
                                  'reproduces_B1000_ci': bool(abs(lo95 - float(st['ci95_lo'])) < 1e-6 and abs(hi95 - float(st['ci95_hi'])) < 1e-6
                                                              and abs(point[i] - float(st['difference'])) < 1e-6)})
            famrows.append({'family': fam, 'K': K, 'backbone': bb, 'epsilon': eps, 'contrast': f"{NAME[a]} minus {'CC-NET-Pretrain' if a == 'VinDrPre' else NAME[b]}", 'dataset': ds,
                            'n_seeds': len(seeds), 'seeds': f'{min(seeds)}-{max(seeds)}' if seeds == list(range(min(seeds), max(seeds) + 1)) else ' '.join(map(str, seeds)),
                            'difference': point[i], 'ci95_lo_B1000': lo95, 'ci95_hi_B1000': hi95,
                            f'bonferroni_lo': lob, 'bonferroni_hi': hib, 'bonferroni_level': 1 - 0.05 / K, 'B_valid': len(bs), 'p_raw': p})
    order = np.argsort([r['p_raw'] for r in famrows]); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (K - rank) * famrows[i]['p_raw'])); famrows[i]['p_holm'] = run
    for r in famrows: r['bonferroni_excludes_0'] = bool(r['bonferroni_lo'] > 0 or r['bonferroni_hi'] < 0); r['holm_reject_0.05'] = r['p_holm'] < 0.05
    rows += famrows
with open(OUT / ('ITEM11_MULTIPLICITY.csv' if B == 10000 else f'_test_ITEM11_B{B}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
json.dump({'all_reproduce': all(c['reproduces_B1000_ci'] for c in checks), 'n_checked': len(checks), 'checks': checks},
          open(OUT / ('ITEM11_REPRODUCTION_CHECK.json' if B == 10000 else f'_test_ITEM11_CHECK_B{B}.json'), 'w'), indent=1)
print('reproduce', all(c['reproduces_B1000_ci'] for c in checks), len(checks))
for r in rows: print(r['family'], r['backbone'], r['epsilon'], r['contrast'], r['dataset'], r['n_seeds'], f"{r['difference']:+.3f}",
                     f"[{r['bonferroni_lo']:+.3f},{r['bonferroni_hi']:+.3f}]", f"p_holm={r['p_holm']:.4f}")
