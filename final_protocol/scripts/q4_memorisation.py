#!/usr/bin/env python3
"""Q4 memorisation check (2026-11-26). CPU only.
Queries: 3,000 CC-NET patches (syn__ rows of the accepted DINOv3 cache) and, as the reference distribution, the 402 CBIS test
patches. Reference set: the 1,104 CBIS training patches (CC-NET's training set, see ccnet_provenance_check_20261110).
Distances (each query vs every training patch, min over the 4 flip orientations of the training patch, same for both query sets):
  * DINOv3 ViT-S/16 CLS features from the accepted cache (unflipped query; train has the 4 flip variants), cosine distance 1-cos.
  * pixel SSIM: Gaussian SSIM (11x11, sigma 1.5) on grayscale [0,1]; exhaustive at 64 px, then refined at 128 px over the union
    of each query's top-10 by DINOv3 and top-10 by SSIM64 (same code as the pre-registered NN audit); distance = 1 - SSIM128.
Reported: fraction of CC-NET patches whose NN distance is below the 1st percentile of the test->train NN distances.
Private outputs (contain CBIS patch paths / pixels): PRIV. Public: summary JSON + distance quantiles (no file names)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

torch.set_num_threads(16)
ACC = str(MDP.LEGACY_RESULTS) + '/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt'
ROOT = Path(str(MDP.WS) + '/analysis/reviewer_q345_20261126')
PRIV = Path(str(MDP.RESULTS) + '/reviewer_q345_20261126/q4_memorisation_private'); PRIV.mkdir(parents=True, exist_ok=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)

b = torch.load(ACC, map_location='cpu', weights_only=False); tr = b['sets']['train_realsyn']; te = b['sets']['cbis_test']
isr = np.array([os.path.basename(p).startswith('real__') for p in tr['relative_paths']])
ri, si = np.where(isr)[0], np.where(~isr)[0]; assert len(ri) == 1104 and len(si) == 3000 and len(te['targets']) == 402
Ftr = F.normalize(tr['features'][ri], dim=-1)            # (1104,4,384) flip variants v=2*vflip+hflip
Fsy = F.normalize(tr['features'][si][:, 0], dim=-1)      # unflipped
Fte = F.normalize(te['features'], dim=-1)
paths = {'train': [tr['link_targets'][i] for i in ri], 'syn': [tr['link_targets'][i] for i in si], 'test': list(te['link_targets'])}
def dino_cos(Q): return torch.stack([Q @ Ftr[:, v].T for v in range(4)]).amax(0)   # (Nq,1104)
C = {'syn': dino_cos(Fsy), 'test': dino_cos(Fte)}
log('dino done')

def load(p, size):
    im = Image.open(p).convert('L')
    if im.size != (size, size): im = im.resize((size, size), Image.BILINEAR, reducing_gap=None)
    return np.asarray(im, dtype=np.float32) / 255.0
I128 = {k: torch.from_numpy(np.stack([load(p, 128) for p in v])) for k, v in paths.items()}
g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
def blur(x):
    x = x.unsqueeze(1); x = F.conv2d(x, g.view(1, 1, 1, 11)); x = F.conv2d(x, g.view(1, 1, 11, 1)); return x.squeeze(1)
C1, C2 = 0.01 ** 2, 0.03 ** 2
def prep(r): mu = blur(r); return mu, blur(r ** 2) - mu ** 2
def ssim_1n(q, refs, mu_r, s_r):
    mq = blur(q[None]); sq = blur(q[None] ** 2) - mq ** 2; cov = blur(refs * q[None]) - mq * mu_r
    return (((2 * mq * mu_r + C1) * (2 * cov + C2)) / ((mq ** 2 + mu_r ** 2 + C1) * (sq + s_r + C2))).mean(dim=(1, 2))
def orients(x): return [x, torch.flip(x, [-1]), torch.flip(x, [-2]), torch.flip(x, [-1, -2])]   # same order as v = 2*vflip+hflip
def down64(x): return F.interpolate(x.unsqueeze(1), size=(64, 64), mode='bilinear', antialias=True, align_corners=False).squeeze(1)
R = I128['train']; o64 = torch.cat(orients(down64(R))); mu64, s64 = prep(o64); o128 = orients(R)
out = {}
for k in ('test', 'syn'):
    Q = I128[k]; Q64 = down64(Q); n = len(Q)
    ss64 = torch.empty(n, 4 * 1104)
    with torch.no_grad():
        for i in range(n): ss64[i] = ssim_1n(Q64[i], o64, mu64, s64)
    ss64 = ss64.view(n, 4, 1104).amax(1)
    best = np.zeros(n); arg = np.zeros(n, int)
    for i in range(n):
        cand = torch.unique(torch.cat([C[k][i].topk(10).indices, ss64[i].topk(10).indices]))
        V = torch.stack([ssim_1n(Q[i], o128[o][cand], *prep(o128[o][cand])) for o in range(4)]).amax(0)
        j = int(V.argmax()); best[i] = float(V[j]); arg[i] = int(cand[j])
    out[k] = {'dino_dist': (1 - C[k].amax(1)).numpy(), 'dino_arg': C[k].argmax(1).numpy(), 'ssim64_max': ss64.amax(1).numpy(),
              'ssim128_dist': 1 - best, 'ssim128_arg': arg}
    log(k, 'ssim done')
np.savez_compressed(PRIV / 'nn_distances_private.npz', **{f'{k}_{m}': v for k in out for m, v in out[k].items()})

summ = {'reference_set': 'CBIS-DDSM train patches (n=1104) = CC-NET training set', 'queries': {'ccnet': 3000, 'cbis_test': 402},
        'orientation': 'min distance over 4 flips of the training patch', 'features': 'DINOv3 ViT-S/16 CLS (accepted cache), cosine distance',
        'ssim': 'Gaussian SSIM exhaustive at 64 px, refined at 128 px on top-10 DINOv3 + top-10 SSIM64 candidates; distance = 1-SSIM128'}
qs = [0, 1, 5, 25, 50, 75, 95, 100]
for m in ('dino_dist', 'ssim128_dist'):
    p1 = float(np.percentile(out['test'][m], 1))
    summ[m] = {'test_to_train_quantiles': dict(zip(map(str, qs), np.percentile(out['test'][m], qs).round(5).tolist())),
               'ccnet_to_train_quantiles': dict(zip(map(str, qs), np.percentile(out['syn'][m], qs).round(5).tolist())),
               'test_p1_threshold': p1, 'n_ccnet_below_test_p1': int((out['syn'][m] < p1).sum()),
               'frac_ccnet_below_test_p1': float((out['syn'][m] < p1).mean()),
               'frac_test_below_test_p1': float((out['test'][m] < p1).mean())}
both = (out['syn']['dino_dist'] < summ['dino_dist']['test_p1_threshold']) & (out['syn']['ssim128_dist'] < summ['ssim128_dist']['test_p1_threshold'])
summ['frac_ccnet_below_test_p1_on_both'] = float(both.mean()); summ['n_ccnet_below_test_p1_on_both'] = int(both.sum())
summ['max_ssim128_ccnet'] = float(1 - out['syn']['ssim128_dist'].min()); summ['max_ssim128_test'] = float(1 - out['test']['ssim128_dist'].min())
(ROOT / 'Q4_MEMORISATION_SUMMARY.json').write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2))

# 8 closest CC-NET -> train pairs by DINOv3 distance (top row CC-NET, bottom row its nearest training patch, best orientation)
order = np.argsort(out['syn']['dino_dist'])[:8]
tiles = []
for i in order:
    j = int(out['syn']['dino_arg'][i])
    s = load(paths['syn'][i], 128); cs = torch.stack([Fsy[i] @ Ftr[j, vv] for vv in range(4)]); o = int(cs.argmax())
    r = orients(torch.from_numpy(load(paths['train'][j], 128))[None])[o][0].numpy()
    rt = torch.from_numpy(np.ascontiguousarray(r))[None]; qp = float(ssim_1n(torch.from_numpy(s), rt, *prep(rt))[0])
    tiles.append((s, r, float(out['syn']['dino_dist'][i]), qp))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 8, figsize=(16, 4.6))
for c, (s, r, d, q) in enumerate(tiles):
    ax[0, c].imshow(s, cmap='gray', vmin=0, vmax=1); ax[1, c].imshow(r, cmap='gray', vmin=0, vmax=1)
    ax[0, c].set_title(f'#{c+1}  d={d:.3f}', fontsize=9); ax[1, c].set_title(f'SSIM={q:.2f}', fontsize=9)
    for a in ax[:, c]: a.axis('off')
ax[0, 0].text(-0.15, 0.5, 'CC-NET', transform=ax[0, 0].transAxes, rotation=90, va='center', ha='right')
ax[1, 0].text(-0.15, 0.5, 'Nearest train', transform=ax[1, 0].transAxes, rotation=90, va='center', ha='right')
fig.suptitle('8 closest CC-NET / CBIS-train pairs (DINOv3 cosine distance d; SSIM of that pair at 128 px, best flip)')
fig.tight_layout(); fig.savefig(PRIV / 'Q4_8_CLOSEST_PAIRS.png', dpi=150)
with open(PRIV / 'Q4_8_CLOSEST_PAIRS_private.json', 'w') as f:
    json.dump([{'rank': c + 1, 'ccnet': paths['syn'][i], 'train': paths['train'][int(out['syn']['dino_arg'][i])], 'dino_dist': t[2], 'ssim128_pair': t[3]}
               for c, (i, t) in enumerate(zip(order, tiles))], f, indent=1)
log('done')
