#!/usr/bin/env python3
"""Item 13: gradient-to-noise ratio (run mean over all optimizer steps of ||sum of clipped per-sample grads|| / ||added noise||,
from the trainer's per-epoch grad_diag, weighted by steps; identical to the R2-lane definition: Real eps1 s42 = 0.00100005).
Swin-T only (the DINOv3 trainer does not log it per run). LR 1e-3.
Item 14: DINOv3 Real eps=0.1, LR 1e-3 vs 1e-2, seeds 42-51: per-seed validation AUPRC (selected checkpoint) and training dynamics."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import json, csv, glob, statistics as st
from pathlib import Path
import numpy as np
ROOT = Path(str(MDP.WS) + '/analysis/reviewer2_20261126'); OUT = ROOT / 'results'
PF = Path(str(MDP.RESULTS) + '/paper_final'); SA = Path(str(MDP.RESULTS) + '/midl_supervisor_additions_20261120/eps01_runs')
R2 = Path(str(MDP.RESULTS) + '/reviewer2_20261126/item6')

def ratio(d):
    p = Path(d) / 'training_results.json'
    if not p.exists(): return None
    g = json.load(open(p)).get('grad_diag')
    if not g: return None
    w = sum(e['logical_steps'] for e in g); return sum(e['sum_clipped_over_noise_norm_mean'] * e['logical_steps'] for e in g) / w

SRC = {  # (eps, arm) -> {seed: dir}
    (0.1, 'Real'): {s: SA / f'swin_Real_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
    (0.1, 'Mixed'): {s: SA / f'swin_Mixed_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
    (0.1, 'Pretrain'): {s: SA / f'swin_SynPre_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
    (0.1, 'Real, matched schedule'): {s: R2 / f'swin_Matched_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
    (0.1, 'Mixed, shuffled labels'): {s: R2 / f'swin_Shuffled_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
    (0.1, 'Real+VinDr'): {s: R2 / f'swin_Filler_eps0.1_lr0.001_seed{s}' for s in range(42, 52)},
}
for eps in [1, 6]:
    for arm, tag in [('Real', 'Real'), ('Real, matched schedule', 'RealMatched'), ('Mixed', 'Mixed')]:
        d = {s: PF / f'eps1_reviewer_controls/runs/R2/{tag}_eps{eps}_lr1e-3_seed{s}' for s in (42, 43, 44)}
        for root in ['eps1_followup/swin_runs', 'lr_tuning_extension/swin_runs']:
            for s in range(45, 52):
                p = PF / root / f'{tag}_eps{eps}_lr1e-3_seed{s}'
                if p.exists() and s not in d: d[s] = p
        SRC[(eps, arm)] = d
if (PF / 'eps1_reviewer_controls/runs/R2/Mixed_eps1_lr1e-3_seed42').exists():
    pass
rows, per = [], {}
for (eps, arm), D in SRC.items():
    v = {s: ratio(d) for s, d in D.items()}; v = {s: x for s, x in v.items() if x is not None}
    per[(eps, arm)] = v
    if len(v) < 2: continue
    a = np.array(list(v.values()))
    rows.append({'model': 'Swin-T', 'epsilon': eps, 'arm': arm, 'n_seeds': len(v), 'seeds': ' '.join(map(str, v)),
                 'snr_mean': a.mean(), 'snr_sd': a.std(ddof=1), 'snr_cv_pct': 100 * a.std(ddof=1) / a.mean()})
for r in rows:
    base = per[(r['epsilon'], 'Real')]; v = per[(r['epsilon'], r['arm'])]
    q = np.array([v[s] / base[s] for s in v if s in base])
    r['ratio_to_Real_same_seed_mean'] = q.mean() if len(q) else ''; r['ratio_to_Real_same_seed_sd'] = q.std(ddof=1) if len(q) > 1 else ''
with open(OUT / 'ITEM13_GRADIENT_TO_NOISE.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (float(f'{v:.4g}') if isinstance(v, float) else v) for k, v in r.items()})
for r in rows: print(r['epsilon'], r['arm'], r['n_seeds'], f"{r['snr_mean']:.3g} ± {r['snr_sd']:.2g}", r['ratio_to_Real_same_seed_mean'])

# ---------------------------------------------------------------- item 14
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc_stats import load_dino_preds
from rc_stats_fast import metrics
r14 = []
for lr, tag in [(1e-3, '0.001'), (1e-2, '0.01')]:
    for s in range(42, 52):
        d = SA / f'dino_Real_eps0.1_lr{tag}_seed{s}'
        tr = json.load(open(d / 'training_trace.json')); m = json.load(open(d / 'training_metadata.json'))
        ep = m['selected_epoch_0based']; elig = [t for t in tr if t['eligible']]; e0 = elig[0]['epoch']
        va = np.array([t['val_auprc_benign'] for t in elig]); tl = np.array([t['train_loss'] for t in tr])
        half = len(elig) // 2
        te = {ds: metrics(*zip(*load_dino_preds(d, ds).values()))['auroc'] for ds in ['cbis_ddsm', 'bcdr']}
        r14.append({'lr': lr, 'seed': s, 'selected_epoch': ep, 'first_eligible_epoch': e0, 'val_auprc_selected': tr[ep]['val_auprc_benign'],
                    'val_auprc_eligible_median': float(np.median(va)), 'val_auprc_eligible_first_half_mean': va[:half].mean(),
                    'val_auprc_eligible_second_half_mean': va[half:].mean(), 'val_auprc_final_epoch': tr[-1]['val_auprc_benign'],
                    'train_loss_epoch0': tl[0], 'train_loss_min': tl.min(), 'train_loss_at_first_eligible': tl[e0], 'train_loss_final': tl[-1],
                    'first_epoch_train_loss_gt_2x_min': int(np.argmax(tl > 2 * tl.min())) if (tl > 2 * tl.min()).any() else '',
                    'test_auroc_cbis': te['cbis_ddsm'], 'test_auroc_bcdr': te['bcdr']})
with open(OUT / 'ITEM14_DINO_REAL_EPS01_PER_SEED.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(r14[0])); w.writeheader()
    for r in r14: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for r in r14: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
