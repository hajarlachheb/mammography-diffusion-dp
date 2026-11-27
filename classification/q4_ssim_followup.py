#!/usr/bin/env python3
"""Q4 follow-up: 8 closest CC-NET/train pairs by SSIM128 (private PNG) + is the SSIM excess explained by low image contrast?"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import json, os, numpy as np, torch
from pathlib import Path
from PIL import Image
PRIV = Path(str(MDP.RESULTS) + '/reviewer_q345_20261126/q4_memorisation_private'); ROOT = Path(__file__).resolve().parent.parent
b = torch.load(str(MDP.LEGACY_RESULTS) + '/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt', map_location='cpu', weights_only=False)
tr = b['sets']['train_realsyn']; isr = np.array([os.path.basename(p).startswith('real__') for p in tr['relative_paths']])
P = {'train': [tr['link_targets'][i] for i in np.where(isr)[0]], 'syn': [tr['link_targets'][i] for i in np.where(~isr)[0]], 'test': list(b['sets']['cbis_test']['link_targets'])}
Z = np.load(PRIV / 'nn_distances_private.npz')
def load(p): im = Image.open(p).convert('L'); im = im.resize((128, 128), Image.BILINEAR) if im.size != (128, 128) else im; return np.asarray(im, np.float32) / 255
sd = {k: np.array([load(p).std() for p in P[k]]) for k in ('syn', 'test')}
thr = float(np.percentile(Z['test_ssim128_dist'], 1)); close = Z['syn_ssim128_dist'] < thr
# contrast-matched reference: test patches resampled to the CC-NET contrast distribution (deciles of syn SD)
edges = np.quantile(sd['syn'], np.linspace(0, 1, 11)); edges[0], edges[-1] = -1, 9
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    ms, mt = (sd['syn'] > lo) & (sd['syn'] <= hi), (sd['test'] > lo) & (sd['test'] <= hi)
    rows.append({'sd_bin': [round(float(max(lo, 0)), 4), round(float(min(hi, 1)), 4)], 'n_ccnet': int(ms.sum()), 'frac_ccnet_below_p1': float(close[ms].mean()),
                 'n_test': int(mt.sum()), 'frac_test_below_p1': float((Z['test_ssim128_dist'][mt] < thr).mean()) if mt.sum() else None})
out = {'pixel_sd_median': {'ccnet': float(np.median(sd['syn'])), 'cbis_test': float(np.median(sd['test']))},
       'spearman_sd_vs_ssim_dist_ccnet': float(__import__('scipy.stats').stats.spearmanr(sd['syn'], Z['syn_ssim128_dist'])[0]),
       'ccnet_below_p1_sd_median': float(np.median(sd['syn'][close])), 'by_ccnet_sd_decile': rows}
(ROOT / 'Q4_SSIM_CONTRAST_CHECK.json').write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
order = np.argsort(Z['syn_ssim128_dist'])[:8]
fig, ax = plt.subplots(2, 8, figsize=(16, 4.6))
for c, i in enumerate(order):
    ax[0, c].imshow(load(P['syn'][i]), cmap='gray', vmin=0, vmax=1); ax[1, c].imshow(load(P['train'][int(Z['syn_ssim128_arg'][i])]), cmap='gray', vmin=0, vmax=1)
    ax[0, c].set_title(f'#{c+1} SSIM={1-Z["syn_ssim128_dist"][i]:.3f}', fontsize=9); ax[1, c].set_title('(train, unflipped)', fontsize=8)
    for a in ax[:, c]: a.axis('off')
fig.suptitle('8 closest CC-NET / CBIS-train pairs by SSIM (128 px; SSIM is max over flips, train shown unflipped)'); fig.tight_layout(); fig.savefig(PRIV / 'Q4_8_CLOSEST_PAIRS_BY_SSIM.png', dpi=150)
