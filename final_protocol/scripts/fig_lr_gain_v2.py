# Reviewer-3 item 10: item-17 LR figure, only change = label "LR 1e-3 (shared)"
#!/usr/bin/env python3
"""Figures for items 16 (AUROC vs eps) and 17 (Mixed-Real gain at LR 1e-5 vs 1e-3) from results/SUMMARY.csv and CONTRASTS.csv."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(str(MDP.WS) + '/analysis/reviewer2_20261126'); FIG = ROOT / 'figures'
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': 0.6,
                     'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444'})
COL = {'Real': '#257de0', 'Mixed': '#f47230', 'Pretrain': '#00b894'}
MK = {'Real': 'o', 'Mixed': 's', 'Pretrain': '^'}
BBN = {'swin': 'Swin-T', 'dino': 'DINOv3'}; DSN = {'cbis_ddsm': 'CBIS-DDSM', 'bcdr': 'BCDR'}

C = [r for r in csv.DictReader(open(ROOT / 'results/CONTRASTS.csv')) if r['item'] == 'item17' and r['metric'] == 'auroc']
fig, ax = plt.subplots(2, 1, figsize=(3.15, 3.0), sharex=True)
GROUPS = [('swin', '0.1'), ('swin', '1'), ('dino', '0.1'), ('dino', '1')]
LRC = {'1e-05': ('#257de0', 'o', 'white', 'LR 1e-5 (reference)'), '0.001': ('#f47230', 's', None, 'LR 1e-3 (shared)')}
rows17 = []
for j, ds in enumerate(['cbis_ddsm', 'bcdr']):
    a = ax[j]; a.axhline(0, color='#888888', lw=0.6, zorder=1)
    for g, (bb, eps) in enumerate(GROUPS):
        for k, (lr, (c, m, mfc, _)) in enumerate(LRC.items()):
            r = [x for x in C if x['backbone'] == bb and x['epsilon'] == eps and x['dataset'] == ds and x['lr'] == lr]
            if not r: continue
            r = r[0]; d, lo, hi = float(r['difference']), float(r['ci95_lo']), float(r['ci95_hi'])
            a.errorbar(g + (k - 0.5) * 0.28, d, yerr=[[d - lo], [hi - d]], fmt=m, ms=3.8, mew=0.9, color=c, mfc=mfc or c, elinewidth=0.9, capsize=1.8, zorder=3)
            rows17.append({'backbone': bb, 'epsilon': eps, 'lr': lr, 'dataset': ds, 'seeds': r['seeds'], 'mixed_minus_real_auroc': round(d, 4),
                           'ci95_lo': round(lo, 4), 'ci95_hi': round(hi, 4)})
    a.set_ylabel(f'{DSN[ds]}\nΔAUROC (Mixed − Real)'); a.grid(True, axis='y', color='#e6e6e6', lw=0.5); a.set_axisbelow(True)
    for s in ['top', 'right']: a.spines[s].set_visible(False)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([f'{BBN[b]}\nε = {e}' for b, e in GROUPS])
h = [Line2D([], [], color=c, marker=m, lw=0, ms=3.8, mfc=mfc or c, label=l) for c, m, mfc, l in LRC.values()]
fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.5)
OUT = Path(str(MDP.WS) + '/analysis/reviewer3_20261127/figures'); fig.savefig(OUT / 'FIG_LR_GAIN_v2.pdf'); fig.savefig(OUT / 'FIG_LR_GAIN_v2.png', dpi=300)
with open(OUT / 'LR_GAIN_v2_NUMBERS.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(rows17[0])); w.writeheader(); w.writerows(rows17)
print('ok', len(rows17))
