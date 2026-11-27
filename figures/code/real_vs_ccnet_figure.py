#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: c96ec5a2ba9ca42e9832e33de0f387bd99fc34337939f020ec964d0e91910269
"""Item 19: Figure 3 redo (Real / CC-NET x Benign / Malignant, 4 per cell), larger panels with row and column labels.
SAME 16 images as the earlier figures: taken from the published manifest (midl_final_experiment_preparation_v1/phaseB_figure/
REAL_VS_SYNTHETIC_FIGURE_MANIFEST.csv, rows CBIS-DDSM and CC-NET; identical sha256 list in midl_stage2_final_results_v1
SYNTHESIS_EXAMPLES_MANIFEST.csv). Every file's sha256 is re-checked on disk; same display rule (raw 8-bit, fixed grey [0,255],
no stretch/crop, channel 0 for RGB CC-NET after verifying identical channels), same panel order."""
import csv, hashlib, numpy as np
from pathlib import Path
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A = Path('$MDP_WORKSPACE/analysis')
OUT = A / 'reviewer2_20261126/figures'
M = list(csv.DictReader(open(A / 'midl_final_experiment_preparation_v1/phaseB_figure/REAL_VS_SYNTHETIC_FIGURE_MANIFEST.csv')))
M2 = list(csv.DictReader(open(A / 'midl_stage2_final_results_v1/manifests/SYNTHESIS_EXAMPLES_MANIFEST.csv')))
ROWS = [('Real', 'CBIS-DDSM'), ('CC-NET', 'CC-NET')]; COLS = ['Benign', 'Malignant']; K = 4
pan, man = {}, []
for ri, (lab, src) in enumerate(ROWS):
    for ci, cl in enumerate(COLS):
        sel = sorted([r for r in M if r['panel_row'] == src and r['panel_class'] == cl], key=lambda r: int(r['panel_index']))
        sel2 = sorted([r for r in M2 if r['panel_row'] == src and r['panel_class'] == cl], key=lambda r: int(r['panel_index']))
        assert len(sel) == K and [r['sha256'] for r in sel] == [r['sha256'] for r in sel2]
        for j, r in enumerate(sel):
            b = Path(r['source_file']).read_bytes(); assert hashlib.sha256(b).hexdigest() == r['sha256'], r['source_file']
            a = np.asarray(Image.open(r['source_file']))
            if a.ndim == 3: assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all(); a = a[..., 0]
            pan[(ri, ci, j)] = a
            man.append({'row': lab, 'source': src, 'class': cl, 'panel_index': j + 1, 'sha256': r['sha256'], 'width': a.shape[1], 'height': a.shape[0]})
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
cell, gap, left, top, bot = 0.82, 0.14, 0.42, 0.30, 0.04
W = left + 2 * K * cell + gap + 0.04; H = top + 2 * cell + bot
fig = plt.figure(figsize=(W, H))
for ri, (lab, src) in enumerate(ROWS):
    y = H - top - (ri + 1) * cell
    fig.text(0.22 / W, (y + cell / 2) / H, lab, rotation=90, ha='center', va='center', fontsize=9, weight='bold')
    for ci in range(2):
        for j in range(K):
            x = left + ci * (K * cell + gap) + j * cell
            ax = fig.add_axes([(x + 0.02) / W, (y + 0.02) / H, (cell - 0.04) / W, (cell - 0.04) / H])
            ax.imshow(pan[(ri, ci, j)], cmap='gray', vmin=0, vmax=255, interpolation='lanczos'); ax.axis('off')
for ci, cl in enumerate(COLS):
    x0 = left + ci * (K * cell + gap)
    fig.text((x0 + K * cell / 2) / W, (H - 0.12) / H, cl, ha='center', va='center', fontsize=9, weight='bold')
    fig.add_artist(plt.Line2D([(x0 + 0.04) / W, (x0 + K * cell - 0.04) / W], [(H - 0.24) / H] * 2, color='#52514e', lw=0.6))
fig.savefig(OUT / 'FIG_ITEM19_REAL_VS_CCNET.pdf'); fig.savefig(OUT / 'FIG_ITEM19_REAL_VS_CCNET.png', dpi=300)
with open(OUT / 'ITEM19_IMAGE_MANIFEST.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, list(man[0])); w.writeheader(); w.writerows(man)
print(f'{W:.2f} x {H:.2f} in; {len(man)} panels, all sha256 verified')
