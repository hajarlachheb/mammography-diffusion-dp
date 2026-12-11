#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2718a454aab8da79f1b9440fbe72d4ef6e7fb041a1fa0b984f7933c837222b2a
"""Does membership leak through the synthetic route? Attack the non-private synthetic-only heads (Syn, seeds 42-44),
the starting point of every Pretrain head. These heads never saw a real patch; CC-NET, which made their training
images, was trained on the 1,104 CBIS-DDSM training patches. Members = those 1,104 patches, non-members = the 192
validation patches (not used by CC-NET). Attacks without shadows (shadows would need CC-NET retrained on halves):
  loss attack (Yeom et al. 2018): score = -cross-entropy;  margin attack: score = logit(true) - logit(other).
Also on the 'hard' group of ckpt_groups.py. For scale, the same two attacks on the non-private Real checkpoint-study
targets at epoch 15 and 300. Output: positive_control/SYN_HEAD_ATTACK.json and a printed table."""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import rankdata
M = Path(sys.argv[1]); C = M / 'ckpt_study'
RES = '$MDP_RESULTS'; WS = '$MDP_WORKSPACE'
START = {'swin': RES + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{}/best_model.pth',
         'dino': WS + '/analysis/table1_completion_study_20261114/runs/dino_SynNP_epsnone_lr0.001_seed{}/best_head.pth'}

def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def attacks(z, y, mem, m):
    z = z.astype(float); i = np.arange(len(y))
    marg = z[i, y] - z[i, 1 - y]
    ce = -(z[i, y] - np.log(np.exp(z).sum(1)))
    return {'loss': auroc(-ce[m], mem[m]), 'margin': auroc(marg[m], mem[m])}

res = {}
for bb in ('swin', 'dino'):
    f = torch.load(M / 'lira' / f'features_{bb}.pt', map_location='cpu', weights_only=False)
    PX, y = f['pool_X'][:, 0], f['pool_y'].numpy().astype(int); mem = f['pool_member'].numpy().astype(int); D = PX.shape[-1]
    S = [np.load(p) for p in sorted((C / 'shadows').glob(f'{bb}_epsinf_Real_shadow*.npz'))]
    i = np.arange(len(y)); PH = np.stack([s['logits_pool'][-1][i, y] - s['logits_pool'][-1][i, 1 - y] for s in S])
    IN = np.stack([s['in_mask'] for s in S]); out_mu = (PH * ~IN).sum(0) / (~IN).sum(0)
    G = {'all': np.ones(len(y), bool), 'hard': out_mu <= np.quantile(out_mu, 0.2)}
    for seed in (42, 43, 44):
        h = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2))
        ck = torch.load(START[bb].format(seed), map_location='cpu', weights_only=False)
        h.load_state_dict({k[5:]: v for k, v in ck['model_state_dict'].items() if k.startswith('head.')} if bb == 'swin' else ck['head_state_dict'])
        h.eval()
        with torch.no_grad(): z = h(PX).numpy()
        acc = float((z.argmax(1) == y).mean())
        for g, m in G.items():
            res.setdefault(f'{bb}/Syn/{g}', []).append({'seed': seed, 'pool_acc': acc, **attacks(z, y, mem, m)})
    for t in sorted((C / 'targets').glob(f'{bb}_epsinf_Real_target*.npz')):
        T = np.load(t)
        for e, ep in enumerate(T['epochs']):
            if ep in (15, 300):
                for g, m in G.items():
                    res.setdefault(f'{bb}/Real_nonDP_ep{ep}/{g}', []).append(attacks(T['logits_pool'][e], y, mem, m))
    for eps in ('1', '0.1'):
        for t in sorted((C / 'targets').glob(f'{bb}_eps{eps}_Pretrain_target*.npz')):
            T = np.load(t)
            for g, m in G.items():
                res.setdefault(f'{bb}/Pretrain_eps{eps}_ep300/{g}', []).append(attacks(T['logits_pool'][-1], y, mem, m))
json.dump(res, open(M / 'positive_control' / 'SYN_HEAD_ATTACK.json', 'w'), indent=1)
print(f"{'model':38s} {'loss':>7s} {'margin':>7s}   (mean [min, max] over 3 seeds)")
for k, rs in res.items():
    s = '  '.join(f"{a}={np.mean([r[a] for r in rs]):.3f} [{min(r[a] for r in rs):.3f},{max(r[a] for r in rs):.3f}]" for a in ('loss', 'margin'))
    print(f'{k:38s} {s}')
