#!/usr/bin/env python3
"""Item 16 v2 (clearer): AUROC vs eps, 2x2, 8 cm wide. Same data as fig16_17.py (results/SUMMARY.csv item16)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(str(MDP.WS) + '/analysis/reviewer2_20261126'); FIG = ROOT / 'figures'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555',
                     'xtick.color': '#333333', 'ytick.color': '#333333', 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
COL = {'Real': '#257de0', 'Mixed': '#f47230', 'Pretrain': '#00b894'}; MK = {'Real': 'o', 'Mixed': 's', 'Pretrain': '^'}
LAB = {'Real': 'Real only', 'Mixed': 'Real + CC-NET', 'Pretrain': 'CC-NET pretrain'}
BBN = {'swin': 'Swin-T', 'dino': 'DINOv3'}; DSN = {'cbis_ddsm': 'CBIS-DDSM', 'bcdr': 'BCDR'}
S = [r for r in csv.DictReader(open(ROOT / 'results/SUMMARY.csv')) if r['item'] == 'item16']
EPS = [0.1, 1, 6, 60]; OFF = {'Real': 0.87, 'Mixed': 1.0, 'Pretrain': 1.15}
YL = {'swin': (0.48, 0.80), 'dino': (0.54, 0.85)}
fig, ax = plt.subplots(2, 2, figsize=(3.15, 3.45), sharex=True, sharey='row')
for i, bb in enumerate(['swin', 'dino']):
    for j, ds in enumerate(['cbis_ddsm', 'bcdr']):
        a = ax[i, j]
        for arm in ['Real', 'Mixed', 'Pretrain']:
            pts = sorted([(float(r['epsilon']), float(r['auroc_mean']), float(r['auroc_sd']), int(r['n'])) for r in S
                          if r['backbone'] == bb and r['dataset'] == ds and r['arm'] == arm])
            x = [e * OFF[arm] for e, *_ in pts]
            a.plot(x, [m for _, m, _, _ in pts], '-', color=COL[arm], lw=1.1, zorder=2, alpha=0.9)
            for xx, (e, m, sd, n) in zip(x, pts):
                a.errorbar(xx, m, yerr=sd, fmt=MK[arm], ms=4.2 if arm != 'Pretrain' else 4.8, mew=1.0, color=COL[arm],
                           elinewidth=0.9, capsize=0, mfc=COL[arm] if n >= 10 else 'white', zorder=3)
        a.set_xscale('log'); a.set_xticks(EPS); a.set_xticklabels(['0.1', '1', '6', '60']); a.minorticks_off()
        a.set_xlim(0.07, 85); a.set_ylim(*YL[bb])
        a.grid(True, axis='y', color='#e8e8e8', lw=0.5); a.set_axisbelow(True)
        for s in ['top', 'right']: a.spines[s].set_visible(False)
        a.set_title(f'{BBN[bb]} · {DSN[ds]}', pad=3, fontweight='bold')
        a.text(0.03, 0.97, 'abcd'[2 * i + j], transform=a.transAxes, ha='left', va='top', fontweight='bold', fontsize=7.5)
        if j == 0: a.set_ylabel('Test AUROC')
h = [Line2D([], [], color=COL[k], marker=MK[k], lw=1.1, ms=4.2, label=LAB[k]) for k in COL]
fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handletextpad=0.35, columnspacing=1.0, handlelength=1.6)
h2 = [Line2D([], [], color='#444444', marker='o', lw=0, ms=4.2, label='10 seeds'),
      Line2D([], [], color='#444444', marker='o', lw=0, ms=4.2, mfc='white', label='3 seeds')]
fig.legend(handles=h2, loc='lower right', ncol=2, frameon=False, bbox_to_anchor=(1.0, -0.01), handletextpad=0.1, columnspacing=0.8)
fig.text(0.02, 0.012, 'Mean ± SD over seeds', fontsize=6.5, color='#444444', ha='left', va='bottom')
fig.tight_layout(rect=(0, 0.075, 1, 0.95), h_pad=0.8, w_pad=0.5)
fig.text(0.55, 0.062, 'Privacy budget ε (log scale)', ha='center', va='bottom', fontsize=7)
fig.savefig(FIG / 'FIG_ITEM16_AUROC_VS_EPS.pdf'); fig.savefig(FIG / 'FIG_ITEM16_AUROC_VS_EPS.png', dpi=300)
