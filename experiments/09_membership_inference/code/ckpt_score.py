#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 5cf92da0c1d76be7dca0b965fc45a94bac89eb508e5e7e637ce8f505ae9ac08c
"""Score the checkpoint study and draw the MIA-vs-utility figure.
For every backbone, epsilon, strategy and saved epoch: offline LiRA (as lira_score.py) with the 16 shadows of the same
configuration at the same epoch as references; members = 1,104 training patches, non-members = 192 validation patches.
Utility = CBIS-DDSM test AUROC (malignant positive = class 0) of the same checkpoint. Means over target seeds 42-44.
Outputs in ckpt_study/: CKPT_STUDY_PER_SEED.csv, CKPT_STUDY_SUMMARY.csv, FIG_MIA_VS_AUROC.pdf/.png."""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, norm
M = Path(sys.argv[1]); C = M / (sys.argv[2] if len(sys.argv) > 2 else 'ckpt_study')

def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def tpr_at(s, y, f=0.01):
    neg = np.sort(s[y == 0])[::-1]; thr = neg[int(np.floor(f * len(neg)))]
    return float((s[y == 1] > thr).mean())
def phi(z, y):
    i = np.arange(len(y)); return z[..., i, y] - z[..., i, 1 - y]
def softmax0(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e[..., 0] / e.sum(-1)

rows = []
for bb in ('swin', 'dino'):
    for eps in ('inf', '0.1', '1', '6'):
        for st in ('Real', 'Mixed', 'Pretrain'):
            sh = sorted((C / 'shadows').glob(f'{bb}_eps{eps}_{st}_shadow*.npz'))
            tg = sorted((C / 'targets').glob(f'{bb}_eps{eps}_{st}_target*.npz'))
            if len(sh) < 16 or len(tg) < 3:
                print('incomplete', bb, eps, st, len(sh), len(tg)); continue
            S = [np.load(f) for f in sh]; y = S[0]['pool_y'].astype(int)
            PH = np.stack([phi(s['logits_pool'].astype(float), y) for s in S])        # shadows x epochs x samples
            IN = np.stack([s['in_mask'] for s in S])[:, None, :]
            mu_out = (PH * ~IN).sum(0) / (~IN).sum(0)                                 # epochs x samples
            sd_out = np.array([np.std((PH[:, e] - mu_out[e])[~IN[:, 0]]) for e in range(PH.shape[1])])
            for f in tg:
                T = np.load(f); member = T['in_mask'].astype(int); seed = int(f.stem[-2:])
                pt = phi(T['logits_pool'].astype(float), y)
                for e, ep in enumerate(T['epochs']):
                    off = (pt[e] - mu_out[e]) / sd_out[e]
                    rows.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'seed': seed, 'epoch': int(ep),
                                 'eps_spent': float(T['eps_spent'][e]),
                                 'cbis_auroc': auroc(softmax0(T['logits_cbis'][e].astype(float)), (T['cbis_y'] == 0).astype(int)),
                                 'bcdr_auroc': auroc(softmax0(T['logits_bcdr'][e].astype(float)), (T['bcdr_y'] == 0).astype(int)),
                                 'mia_auroc': auroc(off, member), 'mia_tpr@1%': tpr_at(off, member)})
with open(C / 'CKPT_STUDY_PER_SEED.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
g = defaultdict(list)
for r in rows: g[(r['backbone'], r['epsilon'], r['strategy'], r['epoch'])].append(r)
summ = []
for k, rs in g.items():
    e = dict(zip(('backbone', 'epsilon', 'strategy', 'epoch'), k)); e['n'] = len(rs)
    for m in ('eps_spent', 'cbis_auroc', 'bcdr_auroc', 'mia_auroc', 'mia_tpr@1%'):
        v = np.array([r[m] for r in rs]); e[m + '_mean'] = float(v.mean()); e[m + '_sd'] = float(v.std(ddof=1))
    summ.append(e)
with open(C / 'CKPT_STUDY_SUMMARY.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
for e in sorted(summ, key=lambda e: (e['backbone'], e['epsilon'], e['strategy'], e['epoch'])):
    print(f"{e['backbone']:4s} eps {e['epsilon']:>3s} {e['strategy']:8s} ep {e['epoch']:3d}  CBIS {e['cbis_auroc_mean']:.3f}  "
          f"MIA {e['mia_auroc_mean']:.3f}  TPR@1% {e['mia_tpr@1%_mean']:.3f}  eps_spent {e['eps_spent_mean']:.2f}")

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888888',
                     'axes.linewidth': 0.6, 'xtick.color': '#555555', 'ytick.color': '#555555', 'pdf.fonttype': 42})
COL = {'Real': '#257de0', 'Mixed': '#f47230', 'Pretrain': '#00b894'}
# line style, marker, marker size, z-order, label. Smaller markers are drawn on top (triangle > circle > diamond > square).
STY = {'inf': ('-', 'o', 4.6, 5, r'$\varepsilon=\infty$'), '6': ('-.', 'D', 4.0, 4, r'$\varepsilon=6$'),
       '1': ('--', 's', 4.6, 3, r'$\varepsilon=1$'), '0.1': (':', '^', 4.4, 6, r'$\varepsilon=0.1$')}
EPS = [e for e in ('inf', '6', '1', '0.1') if any(r['epsilon'] == e for r in summ)]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
for ax, bb, title in zip(axes, ('swin', 'dino'), ('Swin-T', 'DINOv3')):
    ax.axhspan(0.45, 0.55, color='#f0f0f0', lw=0, zorder=0)
    ax.axhline(0.5, color='#aaaaaa', lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.text(0.99, 0.452, 'near chance', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=6, color='#777777')
    for eps in EPS:
        for st in ('Real', 'Mixed', 'Pretrain'):
            pts = sorted([e for e in summ if e['backbone'] == bb and e['epsilon'] == eps and e['strategy'] == st], key=lambda e: e['epoch'])
            if not pts: continue
            ls, mk, ms, z, _ = STY[eps]; base = (eps == 'inf' and st == 'Real')
            ax.plot([p['cbis_auroc_mean'] for p in pts], [p['mia_auroc_mean'] for p in pts], ls=ls, marker=mk, color=COL[st],
                    lw=2.0 if base else 1.1, ms=ms, mec='white', mew=0.5, zorder=z + (0.5 if base else 0))
            if base:
                OFF = {'swin': {}, 'dino': {5: (-4, 5), 15: (4, -4), 50: (4, -2), 100: (2, 4), 200: (-14, -7), 300: (-15, 2)}}[bb]
                for p in pts:
                    ax.annotate(str(p['epoch']), (p['cbis_auroc_mean'], p['mia_auroc_mean']), textcoords='offset points',
                                xytext=OFF.get(p['epoch'], (4, -2)), fontsize=6, color='#444444', zorder=20)
    ax.set_title(title, fontsize=8); ax.set_xlabel('CBIS-DDSM test AUROC'); ax.grid(color='#eeeeee', lw=0.5)
    ax.margins(x=0.03)
axes[0].set_ylabel('MIA AUROC (offline LiRA)')
# two compact keys below the panels: colour = training type, line and marker = privacy budget
H = [Line2D([], [], color=COL[s], lw=2.2, label=s) for s in COL]
H.append(Line2D([], [], color='none', label=' '))
H += [Line2D([], [], color='#555555', ls=STY[e][0], marker=STY[e][1], ms=STY[e][2], lw=1.1, mec='white', mew=0.5, label=STY[e][4]) for e in EPS]
fig.legend(handles=H, loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=len(H), frameon=False, fontsize=6.5,
           handlelength=2.6, columnspacing=1.2)
fig.text(0.5, -0.045, 'Lines join epochs 5, 15, 50, 100, 200 and 300. Thick line: non-private Real, labelled by epoch.',
         ha='center', fontsize=6, color='#555555')
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(C / 'FIG_MIA_VS_AUROC.pdf', bbox_inches='tight'); fig.savefig(C / 'FIG_MIA_VS_AUROC.png', dpi=200, bbox_inches='tight')
print('figure saved')
