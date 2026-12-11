#!/usr/bin/env python3
"""Appendix Figure 5 (AUROC vs eps), redrawn from the values in paper Table 2 so the legend uses the
paper's strategy names (Real, Mixed, Pretrain). Same layout and styling as fig16_v2.py, whose source
SUMMARY.csv lives on the server. Usage: python fig16_from_table2.py <paper.tex> <out_dir>"""
import re, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

tex = Path(sys.argv[1]).read_text(encoding='utf-8'); OUT = Path(sys.argv[2])
tab = tex[tex.index(r'\label{tab:absolute_main}'):]; tab = tab[:tab.index(r'\end{tabular}')]
num = r'\$(?:\\mathbf\{)?([0-9.]+)\}?\\pm([0-9.]+)\$'
D = {}
for line in tab.splitlines():
    m = re.match(r'\s*([0-9.]+) & (Real|Mixed|Pretrain) & ' + num + ' & ' + num + r' & [^&]+ & ' + num + ' & ' + num, line)
    if not m: continue
    e = float(m.group(1)); arm = m.group(2); v = [float(x) for x in m.groups()[2:]]
    for k, (bb, ds) in enumerate([('swin', 'cbis_ddsm'), ('swin', 'bcdr'), ('dino', 'cbis_ddsm'), ('dino', 'bcdr')]):
        n = 10 if e in (0.1, 1.0) or (bb == 'swin' and e == 6 and arm in ('Real', 'Mixed')) else 3
        D[(bb, ds, arm, e)] = (v[2 * k], v[2 * k + 1], n)
assert len(D) == 48, len(D)

plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555',
                     'xtick.color': '#333333', 'ytick.color': '#333333', 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
COL = {'Real': '#257de0', 'Mixed': '#f47230', 'Pretrain': '#00b894'}; MK = {'Real': 'o', 'Mixed': 's', 'Pretrain': '^'}
BBN = {'swin': 'Swin-T', 'dino': 'DINOv3'}; DSN = {'cbis_ddsm': 'CBIS-DDSM', 'bcdr': 'BCDR'}
EPS = [0.1, 1, 6, 60]; OFF = {'Real': 0.87, 'Mixed': 1.0, 'Pretrain': 1.15}
YL = {'swin': (0.48, 0.80), 'dino': (0.54, 0.85)}
fig, ax = plt.subplots(2, 2, figsize=(3.15, 3.45), sharex=True, sharey='row')
for i, bb in enumerate(['swin', 'dino']):
    for j, ds in enumerate(['cbis_ddsm', 'bcdr']):
        a = ax[i, j]
        for arm in ['Real', 'Mixed', 'Pretrain']:
            pts = [(e,) + D[(bb, ds, arm, float(e))] for e in EPS]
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
h = [Line2D([], [], color=COL[k], marker=MK[k], lw=1.1, ms=4.2, label=k) for k in COL]
fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), handletextpad=0.35, columnspacing=1.0, handlelength=1.6)
h2 = [Line2D([], [], color='#444444', marker='o', lw=0, ms=4.2, label='10 seeds'),
      Line2D([], [], color='#444444', marker='o', lw=0, ms=4.2, mfc='white', label='3 seeds')]
fig.legend(handles=h2, loc='lower right', ncol=2, frameon=False, bbox_to_anchor=(1.0, -0.01), handletextpad=0.1, columnspacing=0.8)
fig.text(0.02, 0.012, 'Mean ± SD over seeds', fontsize=6.5, color='#444444', ha='left', va='bottom')
fig.tight_layout(rect=(0, 0.075, 1, 0.95), h_pad=0.8, w_pad=0.5)
fig.text(0.55, 0.062, 'Privacy budget ε (log scale)', ha='center', va='bottom', fontsize=7)
fig.savefig(OUT / 'FIG_ITEM16_AUROC_VS_EPS.pdf'); fig.savefig(OUT / 'FIG_ITEM16_AUROC_VS_EPS.png', dpi=300)
print('saved', len(D))
