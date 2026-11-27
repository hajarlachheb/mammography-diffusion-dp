#!/usr/bin/env python3
"""Item 15: NN-distance table (median, p1, p5) for CC-NET->train and test->train, DINOv3 cosine and 1-SSIM128, and crossings
(fraction of CC-NET below the test p1) before / after removing flat training patches from the reference set.
Removal rules: (A) RULE (fixed 2026-11-26 before this recomputation): training patches with pixel SD (128 px gray [0,1]) below the
1st percentile of the 1,104 training SDs; (B) POST HOC: only training patch #287, identified after the Q4 results as the NN of
160/191 SSIM crossings. After removal, every query whose NN was removed gets a fresh NN with the identical Q4 pipeline
(DINOv3 exact; SSIM64 exhaustive -> SSIM128 on top-10 DINOv3 + top-10 SSIM64 candidates), and the test p1 is recomputed."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import json, os, sys, numpy as np, torch
from pathlib import Path
sys.argv = ['x']
QS = Path(__file__).resolve().parent
src = (QS / 'q4_memorisation.py').read_text()
src = src[:src.index("out = {}")]                      # reuse the exact Q4 setup + SSIM functions, no recomputation of everything
src = src.replace("PRIV.mkdir(parents=True, exist_ok=True)", "")
g = {'__name__': 'q4lib'}; exec(compile(src, 'q4_memorisation.py[setup]', 'exec'), g)
PRIV = g['PRIV']; Z = dict(np.load(PRIV / 'nn_distances_private.npz'))
I128, C, o64, o128, prep, ssim_1n, down64 = (g[k] for k in ['I128', 'C', 'o64', 'o128', 'prep', 'ssim_1n', 'down64'])
mu64, s64 = g['mu64'], g['s64']
sd = I128['train'].flatten(1).std(1, unbiased=False).numpy()
rules = {'none': np.array([], int), 'A_rule_sd_below_train_p1': np.where(sd < np.percentile(sd, 1))[0], 'B_posthoc_hub_287': np.array([287])}

def nn_after(k, removed):
    d_dino, a_dino = Z[f'{k}_dino_dist'].copy(), Z[f'{k}_dino_arg'].copy()
    d_ss, a_ss = Z[f'{k}_ssim128_dist'].copy(), Z[f'{k}_ssim128_arg'].copy()
    if len(removed) == 0: return d_dino, d_ss
    keep = torch.ones(1104, dtype=torch.bool); keep[torch.as_tensor(removed)] = False
    Ck = C[k].clone(); Ck[:, ~keep] = -9
    redo = np.where(np.isin(a_dino, removed) | np.isin(a_ss, removed))[0]
    d_dino = (1 - Ck.amax(1)).numpy()
    Q = I128[k]; Q64 = down64(Q)
    for i in redo:
        s = ssim_1n(Q64[i], o64, mu64, s64).view(4, 1104).amax(0); s[~keep] = -9
        cand = torch.unique(torch.cat([Ck[i].topk(10).indices, s.topk(10).indices]))
        V = torch.stack([ssim_1n(Q[i], o128[o][cand], *prep(o128[o][cand])) for o in range(4)]).amax(0)
        d_ss[i] = 1 - float(V.max())
    return d_dino, d_ss

rows = []; rep = {}
for rule, removed in rules.items():
    D = {k: nn_after(k, removed) for k in ('syn', 'test')}
    for mi, m in enumerate(['DINOv3 cosine distance', '1-SSIM128']):
        t, s = D['test'][mi], D['syn'][mi]; p1 = np.percentile(t, 1)
        rows.append({'removal': rule, 'n_train_removed': len(removed), 'measure': m,
                     'ccnet_median': np.median(s), 'ccnet_p1': np.percentile(s, 1), 'ccnet_p5': np.percentile(s, 5),
                     'test_median': np.median(t), 'test_p1': p1, 'test_p5': np.percentile(t, 5),
                     'n_ccnet_below_test_p1': int((s < p1).sum()), 'frac_ccnet_below_test_p1': float((s < p1).mean()),
                     'n_test_below_test_p1': int((t < p1).sum())})
    both = (D['syn'][0] < np.percentile(D['test'][0], 1)) & (D['syn'][1] < np.percentile(D['test'][1], 1))
    rep[rule] = {'removed_train_idx_private': removed.tolist(), 'removed_sd': sd[removed].round(4).tolist(), 'n_ccnet_below_on_both': int(both.sum())}
    print(rule, len(removed), flush=True)
import csv
out = Path(str(MDP.WS) + '/analysis/reviewer2_20261126/item15')
with open(out / 'ITEM15_NN_TABLE.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
json.dump({'train_sd_p1': float(np.percentile(sd, 1)), 'rules': {k: {kk: vv for kk, vv in v.items() if kk != 'removed_train_idx_private'} | {'n_removed': len(v['removed_train_idx_private'])} for k, v in rep.items()}},
          open(out / 'ITEM15_REMOVAL_RULES.json', 'w'), indent=1)
json.dump(rep, open(PRIV / 'ITEM15_REMOVAL_private.json', 'w'), indent=1)
