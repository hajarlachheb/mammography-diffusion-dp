#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 29001d110d449c1c1ba4a369e5db6ba3e76272103fc02f2b7fae978100b313d0
"""Build FIG2_PAIRWISE_METRICS.csv, FIG2_UPDATED.pdf/.png and FIG2_UPDATED_TABLE.tex from fig2_work/ outputs.
Panel (a) is the accepted example grid (B1_real_vs_synthetic_figure.py output, embedded unchanged, sha-checked).
Panel (b) shows the six comparisons on the class-balanced shared-sampling protocol (mean +- sample SD, 20 draws,
individual draws as small points). Accepted (unstratified) values of the three retained comparisons are listed
in the table next to the balanced re-draws; they are not overwritten."""
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('$MDP_WORKSPACE/analysis/midl_supervisor_additions_20261120')
W = ROOT / 'fig2_work'
EX = Path('$MDP_WORKSPACE/analysis/midl_final_experiment_preparation_v1/phaseB_figure/REAL_VS_SYNTHETIC_FIGURE.png')
EX_SHA = 'b51336662b2be89d60fb8872d0b8c9ccf9302ea7ff11b6aac635d40b8566cbaa'
ACCEPTED = {  # accepted, unstratified, separate FID/FRD streams (sources in FINAL_REPORT.md)
    0: dict(fid=65.97425763301045, fid_sd=3.019736703764757, frd=7.243761720284537, frd_sd=0.8446956242100986, src='harmonized_generator_quality_20261114 / Phase C (FID seed 20261029, FRD seed 20261030)'),
    1: dict(fid=94.14, fid_sd=2.74, frd=7.056, frd_sd=0.744, src='midl_reviewer_controls_20261109/tables/FID_FRD_BCDR.csv (seed 20261109; stored precision)'),
    2: dict(fid=24.594877637777223, fid_sd=0.7303086681249372, frd=5.29785773926694, frd_sd=1.388281992507757, src='Phase C QUALITY_TABLE.csv (patient-disjoint halves)'),
    3: dict(fid=86.41902891559386, fid_sd=3.6672196295839994, frd=6.128830407570874, frd_sd=0.3455349619741494, src='Phase C QUALITY_TABLE.csv (existing but not in Figure 2; unstratified)'),
    4: dict(fid=None, fid_sd=None, frd=4.739170307368028, frd_sd=0.9839150035664476, src='Phase C FRD_V1_RESULTS.csv (FRD only; unstratified image halves)'),
    5: dict(fid=37.42, fid_sd=0.87, frd=4.071, frd_sd=0.388, src='midl_reviewer_controls_20261109/tables/FID_FRD_BCDR.csv (existing but not in Figure 2; unstratified)'),
}
plan = json.load(open(ROOT / 'FIG2_SUBSET_MANIFESTS/SAMPLING_PLAN.json'))
lab = {c['id']: c for c in plan['comparisons']}
f = pd.read_csv(W / 'FID_PER_DRAW.csv'); r = pd.read_csv(W / 'FRD_PER_DRAW.csv'); m = f.merge(r, on=['comparison_id', 'draw', 'seed'])
rows = []
for cid, g in m.groupby('comparison_id'):
    a = ACCEPTED.get(cid, {})
    rows.append({'comparison_id': cid, 'comparison': lab[cid]['label'], 'role': lab[cid]['role'], 'frd_reference_set': lab[cid]['pool_A_frd_reference'],
                 'pool_B': lab[cid]['pool_B'], 'split': lab[cid]['split'] or 'none (different pools)', 'n_per_side': 400, 'per_class_per_side': 200, 'draws': len(g),
                 'fid_mean': g.fid.mean(), 'fid_sd_ddof1': g.fid.std(ddof=1), 'fid_min': g.fid.min(), 'fid_max': g.fid.max(),
                 'frd_v1_mean': g.frd_v1.mean(), 'frd_v1_sd_ddof1': g.frd_v1.std(ddof=1), 'frd_v1_min': g.frd_v1.min(), 'frd_v1_max': g.frd_v1.max(),
                 'accepted_fid_mean': a.get('fid'), 'accepted_fid_sd': a.get('fid_sd'), 'accepted_frd_v1_mean': a.get('frd'), 'accepted_frd_v1_sd': a.get('frd_sd'),
                 'accepted_source': a.get('src', ''), 'sampling': 'class-balanced 200/200 per side; FID and FRD on the same images per draw',
                 'sd_interpretation': 'variation across 20 image subsamples of fixed pools; not generator-training uncertainty'})
T = pd.DataFrame(rows); T.to_csv(ROOT / 'FIG2_PAIRWISE_METRICS.csv', index=False)

# ---------------- figure
assert hashlib.sha256(EX.read_bytes()).hexdigest() == EX_SHA
order = [2, 4, 5, 0, 1, 3]   # within-pool references first, then cross-set distances
names = {0: 'CC-NET vs CBIS-DDSM', 1: 'CC-NET vs BCDR', 2: 'CBIS-DDSM A vs B', 3: 'CBIS-DDSM vs BCDR', 4: 'CC-NET A vs B', 5: 'BCDR A vs B'}
kind = {2: 'within', 4: 'within', 5: 'within', 0: 'cross', 1: 'cross', 3: 'cross'}
new = {3, 4, 5}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
fig = plt.figure(figsize=(7.0, 5.2))
ax0 = fig.add_axes([0.0, 0.40, 1.0, 0.60]); ax0.imshow(plt.imread(EX)); ax0.axis('off')
ax0.text(0.0, 0.98, '(a)', transform=ax0.transAxes, fontsize=9, fontweight='bold', va='top')
for k, (col, xl) in enumerate([('fid', 'FID (Inception-v3, 128 px) ↓'), ('frd_v1', 'FRD$_{v1}$ (radiomics, 128 px) ↓')]):
    ax = fig.add_axes([0.20 + k * 0.42, 0.08, 0.36, 0.27])
    for y, cid in enumerate(order):
        g = m[m.comparison_id == cid][col].values
        c = '#262626' if kind[cid] == 'cross' else '#808080'
        ax.scatter(g, np.full(len(g), y) + np.random.default_rng(cid).uniform(-0.15, 0.15, len(g)), s=4, color='#CCCCCC', zorder=1, linewidths=0)
        ax.errorbar(g.mean(), y, xerr=g.std(ddof=1), fmt='o' if kind[cid] == 'cross' else 's', color=c, ms=4,
                    mfc=c if cid not in new else 'white', capsize=2, lw=1, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[c] + (' *' if c in new else '') for c in order] if k == 0 else [])
    ax.invert_yaxis(); ax.set_xlabel(xl); ax.grid(axis='x', color='#e3e3e3', lw=0.6); ax.set_axisbelow(True)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.axhline(2.5, color='#CCCCCC', lw=0.6)
    if k == 0: ax.text(-0.52, 1.08, '(b)', transform=ax.transAxes, fontsize=9, fontweight='bold')
for ext in ['pdf', 'png']: fig.savefig(ROOT / f'FIG2_UPDATED.{ext}', dpi=300)

# ---------------- table
def fmt(v, s, d): return '--' if v is None or (isinstance(v, float) and np.isnan(v)) else f'${v:.{d}f} \\pm {s:.{d}f}$'
lines = [r'\begin{table}[t]', r'\centering', r'\small',
         r'\caption{Distributional distances at $128\times128$, 400 images per side (200 benign, 200 malignant), mean $\pm$ sample SD over 20 recorded draws. FID uses ImageNet Inception-v3 pool3 features; FRD$_{v1}$ uses frd\_score 1.0.1 radiomics with the first-listed set as normalisation reference. A/B splits are patient-disjoint (CBIS-DDSM), reconstructed-group-disjoint (BCDR) or image-disjoint (CC-NET) and redrawn per draw. SDs reflect image subsampling only, not generator-training variability. ``Accepted'' columns give the previously reported unstratified values where they exist.}',
         r'\label{tab:fig2_distances}', r'\begin{tabular}{llcccc}', r'\hline',
         r'Comparison & Status & FID & FRD$_{v1}$ & Accepted FID & Accepted FRD$_{v1}$ \\', r'\hline']
for cid in [0, 1, 2, 3, 4, 5]:
    t = T[T.comparison_id == cid].iloc[0]
    st = 'retained' if cid < 3 else 'added'
    lines.append(f"{names[cid]} & {st} & {fmt(t.fid_mean, t.fid_sd_ddof1, 1)} & {fmt(t.frd_v1_mean, t.frd_v1_sd_ddof1, 2)} & "
                 f"{fmt(t.accepted_fid_mean, t.accepted_fid_sd, 1) if cid < 3 else '--'} & {fmt(t.accepted_frd_v1_mean, t.accepted_frd_v1_sd, 2) if cid < 3 else '--'} \\\\")
t = T[T.comparison_id == 6].iloc[0]
lines += [r'\hline', f"BCDR vs CBIS-DDSM (BCDR as FRD reference) & sensitivity & {fmt(t.fid_mean, t.fid_sd_ddof1, 1)} & {fmt(t.frd_v1_mean, t.frd_v1_sd_ddof1, 2)} & -- & -- \\\\",
          r'\hline', r'\end{tabular}', r'\end{table}']
(ROOT / 'FIG2_UPDATED_TABLE.tex').write_text('\n'.join(lines) + '\n')
print(T[['comparison', 'fid_mean', 'fid_sd_ddof1', 'frd_v1_mean', 'frd_v1_sd_ddof1', 'accepted_fid_mean', 'accepted_frd_v1_mean']].round(3).to_string())
