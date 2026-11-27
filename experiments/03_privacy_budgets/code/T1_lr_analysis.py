#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2466c6ed27abb427fa39b1e8cfc2d52007517af237cac6ce3065dcd9cb1f3f7c
"""Task 1 analysis (CPU, read-only). Swin-T, eps 6, seeds 42/43/44, arms Real / Mixed / Real matched schedule /
Mixed shuffled labels at lr 1e-5 (existing runs) and 1e-4 / 1e-3 / 1e-2 (new runs, task1_lr_check/runs).

Per run: validation benign AUPRC at the selected checkpoint (the existing selection rule: max val benign AUPRC with
eps in the target window; rc_selections.auprc_gate), test metrics at the selected checkpoint and at the final epoch,
achieved epsilon (full run and at the selected checkpoint).
Best lr per arm = highest seed-mean validation benign AUPRC at the selected checkpoint (test data never used).
Contrasts at each arm's best lr: Mixed - Real, Mixed - matched schedule, Mixed - shuffled labels;
TEST_BOOTSTRAP_95 (B=1000, seed 20261109; CBIS patient-cluster, BCDR image + reconstructed-patient) and SEED_T95_df2,
labelled separately.

lr 1e-5 sources: Real/Mixed/RealMatched = Task-2 retrains (best-checkpoint predictions bit-identical to the stored
runs); Mixed shuffled = stored reviewer-control CPERM runs, final epoch from Task 2b.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '$MDP_RESULTS/paper_final/task2_predictions_final_epoch/scripts')
from T2c_final_epoch_contrasts import dump, contrasts, DS
sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts')
from rc_stats import load_swin_preds
from rc_stats_fast import metrics, MET

PF = Path('$MDP_RESULTS/paper_final'); T1 = PF / 'task1_lr_check'
RC = Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs')
ARMS = {'Real': 'Real', 'Mixed': 'Mixed', 'RealMatched': 'RealMatched', 'MixedShuffled': 'CPERM'}  # task1 name -> T2c key
LRS = {'1e-5': 1e-5, '1e-4': 1e-4, '1e-3': 1e-3, '1e-2': 1e-2}; SEEDS = (42, 43, 44)


def dirs(arm, lr, s):
    """-> (run dir with best-ckpt predictions + training_results.json, final-epoch prediction dir)"""
    if lr != '1e-5':
        d = T1 / 'runs' / f'{arm}_lr{lr}_eps6_seed{s}'; return d, d / 'final_epoch'
    if arm == 'MixedShuffled':
        return RC / f'CPERM_eps6_seed{s}', PF / f'task2_predictions_final_epoch/final_epoch/CPERM_eps6_seed{s}'
    d = PF / f'task2_retrain_final_epoch/runs/{arm}_lr1e-5_eps6_seed{s}'; return d, d / 'final_epoch'


PR = {}; per = []
for arm in ARMS:
    for lr in LRS:
        for s in SEEDS:
            bd, fd = dirs(arm, lr, s)
            tr = json.load(open(bd / 'training_results.json')); sel = tr['rc_selections']['auprc_gate']
            tm = json.load(open(bd / 'test_metrics.json')); assert tm['epoch'] == sel['epoch_index0'], (arm, lr, s)
            if lr != '1e-5':
                assert json.load(open(bd / 'LR_CHECK.json'))['lr_override_confirmed_in_log'], (arm, lr, s)
            for ck, d in (('best', bd), ('final', fd)):
                p = {ds: load_swin_preds(d, ds) for ds in DS}; PR[(arm, lr, s, ck)] = p
                row = {'arm': arm, 'lr': lr, 'seed': s, 'checkpoint': ck,
                       'epoch_1based': sel['epoch_index0'] + 1 if ck == 'best' else len(tr['epsilon']),
                       'val_auprc_benign_selected': round(sel['val'], 4),
                       'epsilon_at_checkpoint': round(sel['epsilon'] if ck == 'best' else tr['epsilon'][-1], 4),
                       'epsilon_full_run': round(tr['epsilon'][-1], 4), 'source': str(d)}
                for ds in DS:
                    ks = sorted(p[ds]); mm = metrics([p[ds][k][0] for k in ks], [p[ds][k][1] for k in ks])
                    row.update({f'{ds}_{k}': round(v, 4) for k, v in mm.items()})
                per.append(row)
dump(per, T1 / 'T1_PER_RUN_METRICS.csv')

# per arm x lr summary and best lr by validation
summ = []; best = {}
for arm in ARMS:
    for lr in LRS:
        rr = [r for r in per if r['arm'] == arm and r['lr'] == lr and r['checkpoint'] == 'best']
        row = {'arm': arm, 'lr': lr, 'val_auprc_benign_mean': round(np.mean([r['val_auprc_benign_selected'] for r in rr]), 4),
               'val_auprc_benign_per_seed': ' / '.join(f"{r['val_auprc_benign_selected']:.4f}" for r in rr)}
        for ds in DS:
            v = np.array([r[f'{ds}_auroc'] for r in rr])
            row[f'{ds}_test_auroc_per_seed'] = ' / '.join(f'{x:.4f}' for x in v)
            row[f'{ds}_test_auroc_mean'] = round(v.mean(), 4); row[f'{ds}_test_auroc_sd_ddof1'] = round(v.std(ddof=1), 4)
        rf = [r for r in per if r['arm'] == arm and r['lr'] == lr and r['checkpoint'] == 'final']
        for ds in DS:
            row[f'{ds}_test_auroc_final_epoch_mean'] = round(np.mean([r[f'{ds}_auroc'] for r in rf]), 4)
        summ.append(row)
    cand = [r for r in summ if r['arm'] == arm]
    b = max(cand, key=lambda r: r['val_auprc_benign_mean']); best[arm] = b['lr']
    for r in cand:
        r['best_lr_by_val'] = r['lr'] == b['lr']
dump(summ, T1 / 'T1_ARM_BY_LR_SUMMARY.csv')
json.dump({'rule': 'highest seed-mean val benign AUPRC at the selected checkpoint', 'best_lr': best},
          open(T1 / 'T1_BEST_LR_PER_ARM.json', 'w'), indent=1)

# contrasts at each arm's best lr (and, for reference, all at 1e-5)
CMP = [('Mixed', 'Real'), ('Mixed', 'RealMatched'), ('Mixed', 'CPERM')]
rows = []
for lab, pick in (('best lr per arm', best), ('all arms at 1e-5 (existing)', {a: '1e-5' for a in ARMS})):
    P = {('swin_t', ARMS[a], s, ck): PR[(a, pick[a], s, ck)] for a in ARMS for s in SEEDS for ck in ('best', 'final')}
    for r in contrasts(P, ('swin_t',), CMP, SEEDS, ('best', 'final')):
        rows.append({'lr_setting': lab, 'lrs_used': ', '.join(f'{k}={pick[k]}' for k in ARMS), **r})
dump(rows, T1 / 'T1_CONTRASTS_AT_BEST_LR.csv')

print('BEST LR:', best)
for r in summ:
    print(f"{r['arm']:14s} {r['lr']:5s} val {r['val_auprc_benign_mean']:.4f}{' *' if r['best_lr_by_val'] else '  '} "
          f"CBIS {r['cbis_ddsm_test_auroc_per_seed']} (mean {r['cbis_ddsm_test_auroc_mean']:.4f})  "
          f"BCDR {r['bcdr_test_auroc_per_seed']} (mean {r['bcdr_test_auroc_mean']:.4f})")
for r in rows:
    if r['metric'] == 'auroc':
        print(f"{r['lr_setting'][:9]:9s} {r['checkpoint']:5s} {r['comparison']:34s} {r['dataset']:9s} {r['delta_mean']:+.4f} "
              f"{r['n_seeds_positive']} boot {r['TEST_BOOTSTRAP_95']} t95 {r['SEED_T95_df2']}")
eps = [r['epsilon_full_run'] for r in per]; print('eps full run range', min(eps), max(eps))
