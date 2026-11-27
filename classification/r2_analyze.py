#!/usr/bin/env python3
"""Reviewer-2 analyses (2026-11-26) on stored per-image predictions only (no training, no selection).
Statistics = accepted implementation: rc_stats_fast (sklearn-equivalent AUROC / average precision), paired bootstrap B=1000,
rng 20261109, patient-group cluster resampling (CBIS patient id; BCDR filename group), difference = mean over seeds of the
seed-specific differences. SD = ddof 1. Multiplicity: B=10000, same index stream for every contrast of a dataset,
two-sided percentile p (floor 1/B), Holm within family, Bonferroni percentile intervals at 1-0.05/K.
Missing runs are skipped and reported (re-run after the new runs finish)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import sys, json, csv, re, hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
WS = Path(MDP.WS)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc_stats import load_swin_preds, load_dino_preds, patient_of
from rc_stats_fast import metrics, paired_bootstrap_all, auroc as fast_auroc

ROOT = WS / 'analysis/reviewer2_20261126'; OUT = ROOT / 'results'; OUT.mkdir(exist_ok=True)
R2 = Path(str(MDP.RESULTS) + '/reviewer2_20261126'); Q345 = Path(str(MDP.RESULTS) + '/reviewer_q345_20261126')
SA = Path(str(MDP.RESULTS) + '/midl_supervisor_additions_20261120'); PF = Path(str(MDP.RESULTS) + '/paper_final')
T1 = WS / 'analysis/table1_completion_study_20261114/runs'; RES = Path(MDP.LEGACY_RESULTS)
DS = ['cbis_ddsm', 'bcdr']; S10 = list(range(42, 52)); S3 = [42, 43, 44]
PROV = {}
for r in csv.DictReader(open(MDP.RUN_PROVENANCE)):
    if r['role'] == 'test_metrics.json':
        PROV[(r['backbone'], float(r['epsilon']), {'Real-only': 'Real', 'Augmentation': 'Mixed', 'SynPre+RealFT': 'Pretrain'}[r['route']],
              int(r['seed']))] = MDP.expand(r['path']).parent
MISSING = []


def locate(bb, arm, eps, s, lr=1e-3):
    """Run directory for (backbone, arm, eps, seed) at the given LR, or None."""
    d = None
    if lr == 1e-5:
        if eps == 0.1: d = SA / 'eps01_runs' / f'{bb}_{arm}_eps0.1_lr1e-05_seed{s}'
        elif eps == 1 and arm in ('Real', 'Mixed'):
            d = (RES / 'CLEAN_RICHARD_STAGE2_v1' / f"CLEAN_RICHARD_S2_{'real' if arm == 'Real' else 'realsyn'}_swin_refmlp_head_dp_eps1_seed{s}" if bb == 'swin'
                 else RES / 'MIDL_DINOV3_LAMBDA_v1/runs' / f"DINOV3_{'real' if arm == 'Real' else 'realsyn'}_vits16_mlp_head_dp_eps1_seed{s}")
    elif lr == 1e-2:
        d = SA / 'eps01_runs' / f'{bb}_{arm}_eps0.1_lr0.01_seed{s}' if eps == 0.1 else None
    elif arm in ('Matched', 'Shuffled', 'Filler') and eps == 0.1:
        d = R2 / 'item6' / f'{bb}_{arm}_eps0.1_lr0.001_seed{s}'
    elif arm == 'VinDrPre':
        d = Q345 / 'q5' / f'{bb}_VinDrPre_eps{eps:g}_lr0.001_seed{s}' if (eps == 0.1 or s <= 44) else R2 / 'item8' / f'{bb}_VinDrPre_eps1_lr0.001_seed{s}'
    elif arm == 'SynNP':   # the exact non-private CC-NET stage-1 heads used to initialise Pretrain (LR 1e-3)
        if s <= 44: d = PF / 'lr_tuning_extension/swin_runs' / f'SynOnlyNP_epsnone_lr1e-3_seed{s}' if bb == 'swin' else T1 / f'dino_SynNP_epsnone_lr0.001_seed{s}'
        else: d = SA / 'synnp_ext' / f'{bb}_SynNP_lr0.001_seed{s}'
    elif eps == 0.1:
        d = SA / 'eps01_runs' / f"{bb}_{ {'Pretrain': 'SynPre'}.get(arm, arm)}_eps0.1_lr0.001_seed{s}"
    elif s <= 44:
        d = PROV.get((bb, float(eps), arm, s))
    elif eps == 1:
        if arm == 'Pretrain': d = Q345 / 'q3' / f'{bb}_CCNETPre_eps1_lr0.001_seed{s}'
        elif bb == 'swin': d = PF / 'eps1_followup/swin_runs' / f'{arm}_eps1_lr1e-3_seed{s}'
        else: d = R2 / 'item7' / f'dino_{arm}_eps1_lr0.001_seed{s}'
    elif eps == 6 and bb == 'swin' and arm in ('Real', 'Mixed'):
        d = PF / 'lr_tuning_extension/swin_runs' / f'{arm}_eps6_lr1e-3_seed{s}'
    if d is None: return None
    d = Path(d)
    ok = (d / 'predictions_cbis_ddsm_test_metrics.csv').exists() if bb == 'swin' else (d / 'test_predictions.csv').exists()
    if ok and (d / 'CONFIG.json').exists() and not (d / 'EVAL_COMPLETE.json').exists() and 'reviewer' in str(d): ok = False  # new runs: evaluated only
    if not ok: MISSING.append(str(d)); return None
    return d


@lru_cache(maxsize=None)
def preds(d, bb, ds): return (load_dino_preds if bb == 'dino' else load_swin_preds)(Path(d), ds)


def dirs(bb, arm, eps, seeds, lr=1e-3):
    out = {s: locate(bb, arm, eps, s, lr) for s in seeds}
    return {s: d for s, d in out.items() if d is not None}


SUMM, CON = [], []
def summarise(bb, arm, eps, D, item, lr=1e-3):
    if len(D) < 2: return
    for ds in DS:
        m = [metrics(*zip(*[P[k] for k in sorted(P)])) for P in (preds(str(d), bb, ds) for d in D.values())]
        au = np.array([x['auroc'] for x in m]); ap = np.array([x['auprc_mal'] for x in m])
        SUMM.append({'item': item, 'backbone': bb, 'arm': arm, 'epsilon': eps, 'lr': lr, 'dataset': ds, 'n': len(D), 'seeds': ' '.join(map(str, D)),
                     'auroc_mean': au.mean(), 'auroc_sd': au.std(ddof=1), 'auprc_mal_mean': ap.mean(), 'auprc_mal_sd': ap.std(ddof=1),
                     'per_seed_auroc': json.dumps(dict(zip(map(str, D), np.round(au, 6).tolist())))})


def keyfilter_127():
    ids = set()
    for f in ['BCDR-D01_dataset/bcdr_d01_img.csv', 'BCDR-D02_dataset/bcdr_d02_img.csv']:
        for r in csv.DictReader(open(Path(str(MDP.DATA) + '/bcdr_raw/BCDR') / f)): ids.add(r['patient_id'].strip())
    return ids
BCDR_IDS = keyfilter_127()


def contrast(bb, label, eps, A, B, item, datasets=DS, mode='patient', lr=''):
    seeds = [s for s in A if s in B]
    if len(seeds) < 2: return
    for ds in datasets:
        a = [preds(str(A[s]), bb, ds) for s in seeds]; b = [preds(str(B[s]), bb, ds) for s in seeds]
        keys = sorted(a[0])
        if mode == 'bcdr127': keys = [k for k in keys if patient_of(k) in BCDR_IDS]
        y = [a[0][k][0] for k in keys]
        for P in a + b: assert set(keys) <= set(P) and [P[k][0] for k in keys] == y
        boot = paired_bootstrap_all(keys, a, b, B=1000, seed=20261109, cluster=(mode != 'image'))
        for m in ['auroc', 'auprc_mal']:
            dif = np.array([metrics(y, [A_[k][1] for k in keys])[m] - metrics(y, [B_[k][1] for k in keys])[m] for A_, B_ in zip(a, b)])
            assert abs(boot[m][0] - dif.mean()) < 1e-9
            CON.append({'item': item, 'backbone': bb, 'contrast': label, 'epsilon': eps, 'lr': lr, 'dataset': ds, 'metric': m, 'bootstrap': mode,
                        'n_images': len(keys), 'n_groups': len({patient_of(k) for k in keys}), 'n_malignant': int(sum(y)),
                        'seeds': ' '.join(map(str, seeds)), 'n_seeds': len(seeds), 'difference': boot[m][0], 'ci95_lo': boot[m][1], 'ci95_hi': boot[m][2],
                        'seed_sd': dif.std(ddof=1), 'n_positive_seeds': int((dif > 0).sum()),
                        'per_seed': json.dumps(dict(zip(map(str, seeds), np.round(dif, 6).tolist())))})


# ------------------------------------------------------------------ item 6 (eps 0.1, LR 1e-3, seeds 42-51)
for bb in ['dino', 'swin']:
    real, mixed = dirs(bb, 'Real', 0.1, S10), dirs(bb, 'Mixed', 0.1, S10)
    summarise(bb, 'Real', 0.1, real, 'item6'); summarise(bb, 'Mixed', 0.1, mixed, 'item6')
    for arm in ['Matched', 'Shuffled', 'Filler']:
        X = dirs(bb, arm, 0.1, S10); summarise(bb, arm, 0.1, X, 'item6')
        contrast(bb, f'{arm} minus Real', 0.1, X, real, 'item6'); contrast(bb, f'{arm} minus Mixed', 0.1, X, mixed, 'item6')
    contrast(bb, 'Mixed minus Real', 0.1, mixed, real, 'item6')

# ------------------------------------------------------------------ item 7 / F2 (eps 1, 10 seeds)
for bb in ['dino', 'swin']:
    R_, M_, P_ = (dirs(bb, a, 1, S10) for a in ['Real', 'Mixed', 'Pretrain'])
    for a, D in zip(['Real', 'Mixed', 'Pretrain'], [R_, M_, P_]): summarise(bb, a, 1, D, 'item7')
    contrast(bb, 'Mixed minus Real', 1, M_, R_, 'item7'); contrast(bb, 'Pretrain minus Real', 1, P_, R_, 'item7')
    contrast(bb, 'Pretrain minus Mixed', 1, P_, M_, 'item7')
    P01, M01 = dirs(bb, 'Pretrain', 0.1, S10), dirs(bb, 'Mixed', 0.1, S10)
    summarise(bb, 'Pretrain', 0.1, P01, 'item7'); contrast(bb, 'Pretrain minus Mixed', 0.1, P01, M01, 'item7')

# ------------------------------------------------------------------ items 8 + 10 (VinDr vs CC-NET pretraining, common seeds)
for bb in ['dino', 'swin']:
    for eps in [0.1, 1]:
        V, C = dirs(bb, 'VinDrPre', eps, S10), dirs(bb, 'Pretrain', eps, S10)
        common = [s for s in V if s in C]; V = {s: V[s] for s in common}; C = {s: C[s] for s in common}
        summarise(bb, 'VinDr Pretrain', eps, V, 'item10'); summarise(bb, 'CC-NET Pretrain', eps, C, 'item10')
        contrast(bb, 'VinDr Pretrain minus CC-NET Pretrain', eps, V, C, 'item10')

# ------------------------------------------------------------------ item 9 (Pretrain after DP fine-tuning minus its exact starting head)
INIT = []
for bb in ['dino', 'swin']:
    H = dirs(bb, 'SynNP', None, S10); summarise(bb, 'Synthetic starting head (no DP fine-tuning)', 'none', H, 'item9')
    hsha = {}
    for s, d in H.items():
        ck = d / ('best_head.pth' if bb == 'dino' else 'best_model.pth'); hsha[s] = hashlib.sha256(ck.read_bytes()).hexdigest()
    for eps in [0.1, 1]:
        P = dirs(bb, 'Pretrain', eps, S10)
        for s, d in P.items():
            c = json.load(open(d / 'CONFIG.json')) if (d / 'CONFIG.json').exists() else {}
            cmd = c.get('command') or []
            flag = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a in ('--init_head', '--pretrained_checkpoint')), None)
            init = c.get('init_checkpoint') or flag
            used = c.get('stage1_checkpoint_sha256') or (hashlib.sha256(Path(init).read_bytes()).hexdigest() if init and Path(init).is_file() else None)
            INIT.append({'backbone': bb, 'epsilon': eps, 'seed': s, 'pretrain_run': d.name, 'init_checkpoint': init,
                         'init_sha256': used, 'starting_head_sha256': hsha.get(s), 'SAME_HEAD': used is not None and used == hsha.get(s)})
        contrast(bb, 'Pretrain (after DP fine-tuning) minus its starting head', eps, P, H, 'item9')

# ------------------------------------------------------------------ item 12 (BCDR grouping sensitivity)
for bb in ['dino', 'swin']:
    for eps in [0.1, 1]:
        pairs = [('Mixed minus Real', dirs(bb, 'Mixed', eps, S10), dirs(bb, 'Real', eps, S10)),
                 ('VinDr Pretrain minus CC-NET Pretrain', dirs(bb, 'VinDrPre', eps, S10), dirs(bb, 'Pretrain', eps, S10))]
        for label, A, B in pairs:
            for mode in ['patient', 'image', 'bcdr127']:
                contrast(bb, label, eps, A, B, 'item12', datasets=['bcdr'], mode=mode)

# ------------------------------------------------------------------ item 16 figure data + item 17 (LR comparison)
for bb in ['dino', 'swin']:
    for eps in [0.1, 1, 6, 60]:
        for arm in ['Real', 'Mixed', 'Pretrain']:
            summarise(bb, arm, eps, dirs(bb, arm, eps, S10), 'item16')
    for eps in [0.1, 1]:
        for lr in [1e-5, 1e-3]:
            M, Rr = dirs(bb, 'Mixed', eps, S3, lr), dirs(bb, 'Real', eps, S3, lr)
            contrast(bb, 'Mixed minus Real', eps, M, Rr, 'item17', lr=lr)


def write(name, rows):
    if not rows: return
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
write('SUMMARY.csv', SUMM); write('CONTRASTS.csv', CON); write('ITEM09_INIT_IDENTITY.csv', INIT)
json.dump(sorted(set(MISSING)), open(OUT / 'MISSING_RUNS.json', 'w'), indent=1)
print('summary rows', len(SUMM), 'contrast rows', len(CON), 'missing', len(set(MISSING)))
