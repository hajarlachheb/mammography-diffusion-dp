#!/usr/bin/env python3
"""Item 18: synthetic-share figure, eps=6, Swin-T, both LRs (1e-5 reference, 1e-3 tuned), seeds 42-44.
Source routing: midl_lambda_tuned_final/LAMBDA_SEED_RESULTS.csv (66 audited fits; prediction_path per run).
AUROC is RECOMPUTED here from each run's per-image prediction CSV (malignant-positive, sklearn roc_auc_score) and checked
against the audited per-seed value (|diff| < 1e-9) and, for LR 1e-5, against the original ablation RESULTS_SUMMARY means."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import csv, json, collections, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7, 'axes.linewidth': 0.6})
A = Path(str(MDP.WS) + '/analysis')
OUT = A / 'reviewer2_20261126/figures'
rows = list(csv.DictReader(open(A / 'midl_lambda_tuned_final/LAMBDA_SEED_RESULTS.csv')))
per = collections.defaultdict(dict); maxdiff = 0
for r in rows:
    lr = '1e-3' if abs(float(r['lr']) - 1e-3) < 1e-12 else '1e-5'
    y, p = [], []
    for x in csv.DictReader(open(r['prediction_path'])): y.append(int(x['malignant_label'])); p.append(float(x['malignant_probability']))
    assert len(y) == int(r['n_test_images'])
    au = roc_auc_score(y, p); maxdiff = max(maxdiff, abs(au - float(r['auroc'])))
    arm = 'Real' if r['condition'] == 'real' else ('Matched Real' if 'matched' in r['condition'] else 'Mixed')
    sv = float(r['schedule_share']); sv = sv * 100 if sv <= 1 and sv > 0 else sv
    share = min([0.0, 20.0, 33.3, 50.0, 66.7, 73.1], key=lambda t: abs(t - sv)); assert abs(share - sv) < 1, sv
    per[(lr, arm, share, r['dataset'])][int(r['seed'])] = au
assert maxdiff < 1e-9, maxdiff
out = []
for (lr, arm, share, ds), d in sorted(per.items()):
    v = np.array([d[s] for s in sorted(d)])
    out.append({'share_pct': share, 'lr': lr, 'arm': arm, 'dataset': ds, 'n': len(v), 'seeds': ' '.join(map(str, sorted(d))),
                'auroc_mean': round(v.mean(), 4), 'auroc_sd_ddof1': round(v.std(ddof=1), 4),
                'per_seed_auroc': json.dumps({str(s): round(d[s], 4) for s in sorted(d)})})
with open(OUT / 'ITEM18_SHARE_NUMBERS.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
# cross-check LR 1e-5 against the original ablation summary (0.20 extension table includes all shares)
orig = {(r['condition'], r['dataset']): float(r['auroc_mean']) for r in csv.DictReader(open(A / 'midl_lambda_0p20_extension_v1/results/RESULTS_SUMMARY.csv'))}
omap = {('Real', 0.0): 'A_real_bs128', ('Mixed', 20.0): 'S_lam0.2_bs128', ('Matched Real', 20.0): 'M_lam0.2_real_bs101', ('Mixed', 33.3): 'S_lam0.3333_bs128',
        ('Matched Real', 33.3): 'M_lam0.3333_real_bs85', ('Mixed', 50.0): 'S_lam0.5_bs128', ('Matched Real', 50.0): 'M_lam0.5_real_bs62',
        ('Mixed', 66.7): 'S_lam0.6667_bs128', ('Matched Real', 66.7): 'M_lam0.6667_real_bs43', ('Mixed', 73.1): 'C_lam0.7310_bs128', ('Matched Real', 73.1): 'M1_lam0.7310_real_bs34'}
xc = []
for r in out:
    if r['lr'] != '1e-5': continue
    o = orig[(omap[(r['arm'], r['share_pct'])], r['dataset'])]; xc.append(abs(o - r['auroc_mean']))
json.dump({'max_abs_recomputed_vs_audited_per_seed': maxdiff, 'n_runs': len(rows) // 2,
           'max_abs_mean_vs_original_ablation_summary_lr1e-5 (4-dp rounding)': max(xc), 'n_compared': len(xc)},
          open(OUT / 'ITEM18_CROSSCHECK.json', 'w'), indent=1)
# figure: 2 panels (CBIS, BCDR); colours = arm, linestyle = LR
fig, axs = plt.subplots(2, 1, figsize=(3.15, 4.6), sharex=True)
C = {'Mixed': '#1f6fb4', 'Matched Real': '#d9822b'}; LS = {'1e-5': ('--', 'o', 'none'), '1e-3': ('-', 'o', None)}
X = [0, 20, 33.3, 50, 66.7, 73.1]
for ax, ds in zip(axs, ['CBIS-DDSM', 'BCDR']):
    for lr in ['1e-5', '1e-3']:
        real = next(r for r in out if r['lr'] == lr and r['arm'] == 'Real' and r['dataset'] == ds)
        for arm in ['Mixed', 'Matched Real']:
            pts = [real] + [r for r in out if r['lr'] == lr and r['arm'] == arm and r['dataset'] == ds]
            pts.sort(key=lambda r: r['share_pct'])
            ls, mk, fc = LS[lr]; off = (-0.6 if arm == 'Mixed' else 0.6)
            ax.errorbar([r['share_pct'] + off for r in pts], [r['auroc_mean'] for r in pts], yerr=[r['auroc_sd_ddof1'] for r in pts],
                        color=C[arm], ls=ls, marker=mk, mfc=fc if fc else C[arm], ms=3, lw=0.9, capsize=1.5, elinewidth=0.6,
                        label=f'{arm}, LR {lr}')
    ax.set_title(ds, fontsize=7, pad=2); ax.set_ylabel('AUROC'); ax.grid(alpha=0.25, lw=0.4)
    ax.set_xticks(X); ax.set_xticklabels(['0', '20', '33.3', '50', '66.7', '73.1'], rotation=45, fontsize=6)
axs[-1].set_xlabel('Synthetic share of training records (%)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=5.5, frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.025))
fig.text(0.01, 0.005, 'Swin-T, ε=6, δ=1e-4; mean ± SD over seeds 42–44. 0% = Real (shared start point).', fontsize=5)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / 'FIG_ITEM18_SHARE_AUROC.pdf'); fig.savefig(OUT / 'FIG_ITEM18_SHARE_AUROC.png', dpi=300)
print(json.load(open(OUT / 'ITEM18_CROSSCHECK.json')))
