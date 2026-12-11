#!/usr/bin/env python3
"""Summary figure: Mixed-minus-Real test AUROC gain against the privacy budget, per backbone and test set.
Selected learning rate 1e-3 (solid, 95% paired patient-bootstrap CI), reference rate 1e-5 (dashed, seeds 42-44),
and Real + VinDr minus Real at eps = 0.1 (star). Filled markers: ten seeds, hollow: three."""
import csv
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.5, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555', 'xtick.major.size': 2.5, 'ytick.major.size': 2.5})

rows = list(csv.DictReader(open(EXP / '03_privacy_budgets/results/R2_CONTRASTS.csv'))) + \
       list(csv.DictReader(open(EXP / '06_controls_and_statistics/results/R3_CONTRASTS.csv')))
rows = [r for r in rows if r['metric'] == 'auroc']


def get(item, bb, contrast, eps, ds, lr=None):
    m = [r for r in rows if r['item'] == item and r['backbone'] == bb and r['contrast'] == contrast
         and float(r['epsilon']) == eps and r['dataset'] == ds and (lr is None or (r['lr'] and float(r['lr']) == lr))]
    assert len(m) == 1, (item, bb, contrast, eps, ds, lr, len(m))
    r = m[0]
    return float(r['difference']), float(r['ci95_lo']), float(r['ci95_hi']), int(r['n_seeds'])


import re


def swin_eps6_ten_seeds(ds):
    """Swin-T eps = 6, seeds 42-51, accepted selection rule (eps1_6_controls), patient-bootstrap 95% CI."""
    name = {'cbis_ddsm': 'CBIS-DDSM', 'bcdr': 'BCDR'}[ds]
    m = [r for r in csv.DictReader(open(EXP / '06_controls_and_statistics/results/eps1_6_controls/CONTRASTS.csv'))
         if r['metric'] == 'auroc' and r['eps_target'] == '6' and r['contrast'] == 'Mixed - Real'
         and r['seed_set'] == 'seeds 42-51' and r['setting'].startswith('accepted rule') and r['dataset'] == name]
    assert len(m) == 1, len(m)
    lo, hi = map(float, re.findall(r'[-+]\d\.\d+', m[0]['TEST_BOOT95_PATIENT'])[:2])
    return float(m[0]['mean']), lo, hi, 10


EPS = [0.1, 1.0, 6.0, 60.0]
BB = {'swin': ('Swin-T', '#2b6cb0', 'o', 0.9), 'dino': ('DINOv3', '#c0562b', 's', 1.1)}
DS = [('cbis_ddsm', 'CBIS-DDSM (in-domain)'), ('bcdr', 'BCDR (external)')]

fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.35), sharey=True)
for ax, (ds, title) in zip(axes, DS):
    ax.axhline(0, color='#888888', lw=0.6, zorder=1)
    for bb, (lab, c, mk, off) in BB.items():
        sel, ref = [], []
        for e in EPS:
            if e <= 1:
                sel.append(get('item6' if e == 0.1 else 'item7', bb, 'Mixed minus Real', e, ds))
                ref.append(get('item17', bb, 'Mixed minus Real', e, ds, lr=1e-5))
            else:
                sel.append(swin_eps6_ten_seeds(ds) if (bb == 'swin' and e == 6.0)
                           else get('r3_item9', bb, 'Mixed minus Real', e, ds, lr=1e-3))
                ref.append(get('r3_item9', bb, 'Mixed minus Real', e, ds, lr=1e-5))
        xs = [e * off for e in EPS]
        ax.plot(xs, [d for d, *_ in ref], ls=(0, (3, 2)), lw=0.9, color=c, alpha=0.6, zorder=2)
        ax.plot(xs, [d for d, *_ in sel], lw=1.3, color=c, zorder=3)
        for x, (d, lo, hi, n) in zip(xs, sel):
            ax.errorbar(x, d, yerr=[[d - lo], [hi - d]], fmt=mk, ms=4, color=c, mfc=c if n >= 10 else 'white',
                        mew=0.9, elinewidth=0.8, capsize=0, zorder=4)
        d, lo, hi, _ = get('item6', bb, 'Filler minus Real', 0.1, ds)
        ax.errorbar(0.1 * off * 0.72, d, yerr=[[d - lo], [hi - d]], fmt='*', ms=6.5, color=c, mec='white', mew=0.4,
                    elinewidth=0.8, capsize=0, zorder=5)
    ax.set_xscale('log'); ax.set_xticks(EPS); ax.set_xticklabels(['0.1', '1', '6', '60']); ax.minorticks_off()
    ax.set_xlim(0.055, 85); ax.set_xlabel('Privacy budget ε')
    ax.set_title(title, fontsize=7, pad=2)
    ax.grid(True, axis='y', color='#e8e8e8', lw=0.5); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
axes[0].set_ylabel('ΔAUROC\n(Mixed − Real)', fontsize=6.5)
h = [Line2D([], [], color=c, marker=mk, lw=1.3, ms=4, label=lab) for lab, c, mk, _ in BB.values()] + \
    [Line2D([], [], color='#777777', lw=0.9, ls=(0, (3, 2)), label='lr $10^{-5}$ (reference)'),
     Line2D([], [], color='#777777', marker='*', lw=0, ms=6.5, label='Real + VinDr − Real')]
fig.legend(handles=h, loc='center right', ncol=1, frameon=False, handletextpad=0.3, labelspacing=0.5,
           bbox_to_anchor=(1.0, 0.55))
fig.tight_layout(rect=(0, 0, 0.78, 1), w_pad=0.6)
fig.savefig(ROOT / 'figures/FIG_GAIN_VS_EPS.pdf', bbox_inches='tight', pad_inches=0.02); fig.savefig(ROOT / 'figures/FIG_GAIN_VS_EPS.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved')
