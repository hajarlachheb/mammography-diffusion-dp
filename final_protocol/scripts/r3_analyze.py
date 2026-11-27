#!/usr/bin/env python3
"""Reviewer-3 reanalysis (2026-11-27), stored predictions only, no training.
Reuses the reviewer-2 library (r2_analyze.py up to item 6): same loaders, rc_stats_fast, patient-group cluster bootstrap B=1000 rng 20261109.
item5: (Mixed-Real at eps0.1) - (Mixed-Real at eps1), seeds 42-51, AUROC; same resampled patient set applied to all four runs per seed.
item6: reformatted ITEM11_MULTIPLICITY.csv.  item7: VinDr-Pretrain absolute.  item8: BCDR-127 counts + VinDr-CC-NET on subset.
item9: Mixed-Real at LR 1e-5 vs 1e-3, eps 6 and 60, seeds 42-44.  item12: Pretrain minus its synthetic starting head."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import csv, json
from pathlib import Path
import numpy as np
R2 = Path(str(MDP.WS) + '/analysis/reviewer2_20261126')
SRC = Path(__file__).resolve().parent / 'r2_analyze.py'; src = SRC.read_text(); src = src[:src.index('# ------------------------------------------------------------------ item 6')]
g = {'__name__': 'r2lib', '__file__': str(SRC)}; exec(compile(src, 'r2_analyze.py[lib]', 'exec'), g)
dirs, preds, patient_of, auroc, contrast, CON, summarise, SUMM, BCDR_IDS, PROV = (g[k] for k in
    ['dirs', 'preds', 'patient_of', 'fast_auroc', 'contrast', 'CON', 'summarise', 'SUMM', 'BCDR_IDS', 'PROV'])
OUT = Path(__file__).resolve().parents[1] / 'results'; S10 = list(range(42, 52))
def wcsv(name, rows):
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

# ---------------- item 5: difference-in-differences
rows5 = []
for bb in ['swin', 'dino']:
    D = {(a, e): dirs(bb, a, e, S10) for a in ['Real', 'Mixed'] for e in [0.1, 1]}
    seeds = [s for s in S10 if all(s in v for v in D.values())]
    for ds in ['cbis_ddsm', 'bcdr']:
        P0 = preds(str(D[('Real', 0.1)][seeds[0]]), bb, ds); keys = sorted(P0); y = np.array([P0[k][0] for k in keys])
        arr = {}
        for (a, e), dd in D.items():
            for s in seeds:
                P = preds(str(dd[s]), bb, ds); assert [P[k][0] for k in keys] == y.tolist(); arr[(a, e, s)] = np.array([P[k][1] for k in keys])
        def stat(idx):
            au = {k: auroc(y[idx], v[idx]) for k, v in arr.items()}
            g01 = np.array([au[('Mixed', 0.1, s)] - au[('Real', 0.1, s)] for s in seeds]); g1 = np.array([au[('Mixed', 1, s)] - au[('Real', 1, s)] for s in seeds])
            return g01, g1
        g01, g1 = stat(np.arange(len(keys))); did = g01 - g1
        pats = np.array([patient_of(k) for k in keys]); up = np.unique(pats); grp = {p: np.where(pats == p)[0] for p in up}
        rng = np.random.default_rng(20261109); bs = []
        for _ in range(1000):
            idx = np.concatenate([grp[p] for p in rng.choice(up, len(up), replace=True)])
            if y[idx].min() == y[idx].max(): continue
            a, b = stat(idx); bs.append([a.mean(), b.mean(), (a - b).mean()])
        bs = np.array(bs); ci = np.percentile(bs, [2.5, 97.5], axis=0)
        rows5.append({'backbone': bb, 'dataset': ds, 'n_seeds': len(seeds), 'seeds': f'{seeds[0]}-{seeds[-1]}',
                      'gain_eps0.1': g01.mean(), 'gain_eps0.1_lo': ci[0, 0], 'gain_eps0.1_hi': ci[1, 0],
                      'gain_eps1': g1.mean(), 'gain_eps1_lo': ci[0, 1], 'gain_eps1_hi': ci[1, 1],
                      'did_eps0.1_minus_eps1': did.mean(), 'did_ci95_lo': ci[0, 2], 'did_ci95_hi': ci[1, 2],
                      'did_seed_sd': did.std(ddof=1), 'n_seeds_did_positive': int((did > 0).sum()), 'B_valid': len(bs)})
wcsv('R3_ITEM05_DID_EPS01_MINUS_EPS1.csv', rows5)

# ---------------- item 6: multiplicity table
rows6 = [{'family': r['family'], 'K': r['K'], 'contrast': r['contrast'], 'backbone': {'swin': 'Swin-T', 'dino': 'DINOv3'}[r['backbone']],
          'epsilon': r['epsilon'], 'dataset': r['dataset'], 'n_seeds': r['n_seeds'], 'seeds': r['seeds'], 'difference': float(r['difference']),
          'ci95_lo': float(r['ci95_lo_B1000']), 'ci95_hi': float(r['ci95_hi_B1000']), 'bonferroni_level': float(r['bonferroni_level']),
          'bonferroni_lo': float(r['bonferroni_lo']), 'bonferroni_hi': float(r['bonferroni_hi']), 'p_raw': float(r['p_raw']), 'p_holm': float(r['p_holm']),
          'holm_reject_0.05': r['holm_reject_0.05'], 'bonferroni_excludes_0': r['bonferroni_excludes_0'], 'B': r['B_valid']}
         for r in csv.DictReader(open(R2 / 'results/ITEM11_MULTIPLICITY.csv'))]
wcsv('R3_ITEM06_MULTIPLICITY_28.csv', rows6)

# ---------------- item 7: VinDr-Pretrain absolute (and CC-NET Pretrain for reference)
rows7 = [{'backbone': r['backbone'], 'arm': r['arm'], 'epsilon': r['epsilon'], 'dataset': r['dataset'], 'n': r['n'], 'seeds': r['seeds'],
          'auroc_mean': float(r['auroc_mean']), 'auroc_sd': float(r['auroc_sd']), 'auprc_mal_mean': float(r['auprc_mal_mean']), 'auprc_mal_sd': float(r['auprc_mal_sd'])}
         for r in csv.DictReader(open(R2 / 'results/SUMMARY.csv')) if r['item'] == 'item10']
wcsv('R3_ITEM07_VINDR_PRETRAIN_ABSOLUTE.csv', rows7)

# ---------------- item 8: BCDR-127 counts + VinDr - CC-NET on subset (AUROC + AUPRC)
P = preds(str(dirs('swin', 'Real', 1, [42])[42]), 'swin', 'bcdr'); Pd = preds(str(dirs('dino', 'Real', 1, [42])[42]), 'dino', 'bcdr')
rows8 = []
for name, PP in [('swin', P), ('dino', Pd)]:
    for sub in ['all', 'bcdr127']:
        keys = [k for k in PP if sub == 'all' or patient_of(k) in BCDR_IDS]
        lab = {}
        for k in keys: lab.setdefault(patient_of(k), set()).add(PP[k][0])
        rows8.append({'backbone_loader': name, 'subset': sub, 'images': len(keys), 'images_malignant': sum(PP[k][0] for k in keys),
                      'images_benign': sum(1 - PP[k][0] for k in keys), 'groups': len(lab), 'groups_benign_only': sum(v == {0} for v in lab.values()),
                      'groups_malignant_only': sum(v == {1} for v in lab.values()), 'groups_both': sum(v == {0, 1} for v in lab.values())})
wcsv('R3_ITEM08_BCDR127_COUNTS.csv', rows8)
for bb in ['swin', 'dino']:
    for eps in [0.1, 1]:
        contrast(bb, 'VinDr Pretrain minus CC-NET Pretrain', eps, dirs(bb, 'VinDrPre', eps, S10), dirs(bb, 'Pretrain', eps, S10), 'r3_item8', ['bcdr'], 'bcdr127')

# ---------------- item 9: LR 1e-5 vs 1e-3 at eps 6 and 60 (seeds 42-44)
RES = Path(MDP.LEGACY_RESULTS)
def d15(bb, arm, eps, s):
    t = 'real' if arm == 'Real' else 'realsyn'
    if bb == 'swin':
        return RES / ('CLEAN_RICHARD_STAGE1_v1' if eps == 6 else 'CLEAN_RICHARD_STAGE2_v1') / f"CLEAN_RICHARD_S{1 if eps == 6 else 2}_{t}_swin_refmlp_head_dp_eps{eps}_seed{s}"
    return RES / 'MIDL_DINOV3_LAMBDA_v1/runs' / f'DINOV3_{t}_vits16_mlp_head_dp_eps{eps}_seed{s}'
for bb in ['swin', 'dino']:
    for eps in [6, 60]:
        M5 = {s: d15(bb, 'Mixed', eps, s) for s in (42, 43, 44)}; R5 = {s: d15(bb, 'Real', eps, s) for s in (42, 43, 44)}
        contrast(bb, 'Mixed minus Real', eps, M5, R5, 'r3_item9', lr='1e-05')
        M3 = {s: PROV[(bb, float(eps), 'Mixed', s)] for s in (42, 43, 44)}; R3 = {s: PROV[(bb, float(eps), 'Real', s)] for s in (42, 43, 44)}
        contrast(bb, 'Mixed minus Real', eps, M3, R3, 'r3_item9', lr='0.001')
        summarise(bb, 'Real', eps, R5, 'r3_item9', lr=1e-5); summarise(bb, 'Mixed', eps, M5, 'r3_item9', lr=1e-5)
        summarise(bb, 'Real', eps, R3, 'r3_item9', lr=1e-3); summarise(bb, 'Mixed', eps, M3, 'r3_item9', lr=1e-3)

# ---------------- item 12: from reviewer-2 item 9 contrasts
rows12 = [{'backbone': r['backbone'], 'epsilon': r['epsilon'], 'dataset': r['dataset'], 'metric': r['metric'], 'seeds': r['seeds'],
           'gain_over_starting_head': float(r['difference']), 'ci95_lo': float(r['ci95_lo']), 'ci95_hi': float(r['ci95_hi']),
           'n_positive_seeds': r['n_positive_seeds']} for r in csv.DictReader(open(R2 / 'results/CONTRASTS.csv')) if r['item'] == 'item9']
wcsv('R3_ITEM12_FT_GAIN_OVER_START_HEAD.csv', rows12)
wcsv('R3_CONTRASTS.csv', CON); wcsv('R3_SUMMARY.csv', SUMM)
print('ok', len(rows5), len(CON), len(SUMM))
