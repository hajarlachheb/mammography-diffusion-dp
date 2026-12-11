#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a1cc2c05c6dca18bfe1ca8d320b7c9336b74966123cefe3b34052211b6642022
"""DINOv3 eps=0.1 gradient-to-noise ratio: reproduction check and table.
Reproduction: best_head.pth sha256 and selected epoch of each logging rerun must equal the run in the paper.
Ratio: run mean over all optimizer steps of ||sum clipped g|| / ||noise|| (noise norm = sigma * C * sqrt(d), the
expected norm logged by train_dino_diag.py), as item13_14.py for Swin-T. Output: DINOV3_GRADIENT_TO_NOISE_EPS01.csv."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
D = Path('$MDP_RESULTS/dinov3_grad_to_noise_eps01')
ORIG = {'Real': Path('$MDP_RESULTS/midl_supervisor_additions_20261120/eps01_runs'),
        'Mixed': Path('$MDP_RESULTS/midl_supervisor_additions_20261120/eps01_runs'),
        'Shuffled': Path('$MDP_RESULTS/reviewer2_20261126/item6')}
LABEL = {'Real': 'Real', 'Mixed': 'Mixed', 'Shuffled': 'Mixed, shuffled labels'}
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else list(range(42, 52))


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def sel_epoch(d):
    m = json.load(open(d / 'training_metadata.json'))
    return (m['selected_epoch_0based'], round(m['val_auprc_benign_selected'], 9))


chk, R = [], {}
for arm in ('Real', 'Mixed', 'Shuffled'):
    for s in SEEDS:
        name = f'dino_{arm}_eps0.1_lr0.001_seed{s}'; new, old = D / name, ORIG[arm] / name
        if not (new / 'GRADIENT_DIAGNOSTICS.json').exists():
            chk.append((name, 'MISSING', '', '')); continue
        same = sha(new / 'best_head.pth') == sha(old / 'best_head.pth')
        e_new, e_old = sel_epoch(new), sel_epoch(old)
        chk.append((name, 'OK' if same and e_new == e_old else 'MISMATCH', e_new, e_old))
        g = json.load(open(new / 'GRADIENT_DIAGNOSTICS.json'))
        R[(arm, s)] = float(np.mean([e['clipped_sum_norm'] / e['noise_norm_expected'] for e in g]))
print('reproduction (best_head sha256 and selected epoch vs paper run):')
for c in chk: print('  ', *c)
rows = []
for arm in ('Real', 'Mixed', 'Shuffled'):
    ss = [s for s in SEEDS if (arm, s) in R and ('Real', s) in R]
    if not ss: continue
    v = np.array([R[(arm, s)] for s in ss]); rr = np.array([R[(arm, s)] / R[('Real', s)] for s in ss])
    sd = lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0
    rows.append({'model': 'DINOv3', 'epsilon': 0.1, 'arm': LABEL[arm], 'n_seeds': len(ss), 'seeds': ' '.join(map(str, ss)),
                 'snr_mean': float(f'{v.mean():.4g}'), 'snr_sd': float(f'{sd(v):.4g}'), 'snr_cv_pct': float(f'{100 * sd(v) / v.mean():.4g}'),
                 'ratio_to_Real_same_seed_mean': float(f'{rr.mean():.4g}'), 'ratio_to_Real_same_seed_sd': float(f'{sd(rr):.4g}')})
with open(D / 'DINOV3_GRADIENT_TO_NOISE_EPS01.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
print('all_reproduce', all(c[1] == 'OK' for c in chk))
