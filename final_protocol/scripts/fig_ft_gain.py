#!/usr/bin/env python3
"""Reviewer-3 item 12: AUROC gain of DP fine-tuning over the synthetic (non-private) starting head, 10 seeds, paired patient bootstrap 95% CI."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555', 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
R = [r for r in csv.DictReader(open(ROOT / 'results/R3_ITEM12_FT_GAIN_OVER_START_HEAD.csv')) if r['metric'] == 'auroc']
G = [('swin', '0.1'), ('swin', '1'), ('dino', '0.1'), ('dino', '1')]; BBN = {'swin': 'Swin-T', 'dino': 'DINOv3'}
DS = {'cbis_ddsm': ('CBIS-DDSM', '#257de0', 'o'), 'bcdr': ('BCDR', '#f47230', 's')}
fig, a = plt.subplots(figsize=(3.15, 1.9)); a.axhline(0, color='#888888', lw=0.6, zorder=1)
for g, (bb, e) in enumerate(G):
    for k, (ds, (lab, c, m)) in enumerate(DS.items()):
        r = [x for x in R if x['backbone'] == bb and x['epsilon'] == e and x['dataset'] == ds][0]
        d, lo, hi = float(r['gain_over_starting_head']), float(r['ci95_lo']), float(r['ci95_hi'])
        a.errorbar(g + (k - 0.5) * 0.28, d, yerr=[[d - lo], [hi - d]], fmt=m, ms=4, color=c, elinewidth=0.9, capsize=0, zorder=3)
a.set_xticks(range(4)); a.set_xticklabels([f'{BBN[b]}\nε = {e}' for b, e in G]); a.set_xlim(-0.5, 3.5)
a.set_ylabel('ΔAUROC vs starting head'); a.grid(True, axis='y', color='#e8e8e8', lw=0.5); a.set_axisbelow(True)
for s in ['top', 'right']: a.spines[s].set_visible(False)
a.legend(handles=[Line2D([], [], color=c, marker=m, lw=0, ms=4, label=l) for l, c, m in DS.values()], loc='upper left', frameon=False, handletextpad=0.2)
fig.tight_layout(); fig.savefig(ROOT / 'figures/FIG_FT_GAIN_OVER_START_HEAD.pdf'); fig.savefig(ROOT / 'figures/FIG_FT_GAIN_OVER_START_HEAD.png', dpi=300)
