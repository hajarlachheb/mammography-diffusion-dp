#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2d568cc8495c0518928db030de456c013e9a3f63177f2a41db7e60c6cae9e86d
"""Train one LiRA shadow head (online LiRA, Carlini et al. 2022) with the recipe of the paper's head trainer.

Usage: lira_shadow.py FEATDIR OUTDIR BACKBONE EPS STRATEGY K
  BACKBONE in {swin, dino}; EPS in {inf, 0.1, 1, 6, 60}; STRATEGY in {Real, Mixed, Pretrain}; K = shadow index.
In-set: a random half (648) of the 1,296-patch pool (1,104 training + 192 validation patches), drawn with
numpy default_rng(10_000 + K); the same K gives the same half in every configuration. Mixed adds all 3,000 CC-NET
patches. Pretrain starts from the non-private synthetic-only starting head of seed 42 + K % 3.
Recipe (as the paper's trainer): head Linear(D, D/2)-LeakyReLU(0.2)-Linear(D/2, 2); AdamW, weight decay 1e-8;
CrossEntropy with label smoothing 0.1; batch 128; 300 epochs; flip variant drawn uniformly per sample draw;
DP: Opacus make_private_with_epsilon (RDP, delta 1e-4, clip 1.0, Poisson sampling, secure_mode False);
learning rate 1e-3 private, 1e-2 non-private Real and Mixed. Selection: highest benign-positive AUPRC on the
648 out-patches (the shadow's analogue of the validation set), tie -> lower loss, DP runs only within
[0.75, 1.05] x target epsilon. Output: logits of the selected head on all 1,296 pool patches (variant 0).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score

FEAT, OUTD, BB, EPS, ST, K = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
out = OUTD / f'{BB}_eps{EPS}_{ST}_k{K:02d}.npz'
if out.exists():
    sys.exit(0)
OUTD.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
seed = 1000 + K
np.random.seed(seed); torch.manual_seed(seed)
RES = '$MDP_RESULTS'
WS = '$MDP_WORKSPACE'
START = {'swin': RES + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{}/best_model.pth',
         'dino': WS + '/analysis/table1_completion_study_20261114/runs/dino_SynNP_epsnone_lr0.001_seed{}/best_head.pth'}

f = torch.load(f'{FEAT}/features_{BB}.pt', map_location='cpu', weights_only=False)
PX, Py = f['pool_X'], f['pool_y']; N0 = len(Py); assert N0 == 1296
perm = np.random.default_rng(10_000 + K).permutation(N0)
in_mask = np.zeros(N0, bool); in_mask[perm[:N0 // 2]] = True
X, y = PX[in_mask], Py[in_mask]
if ST == 'Mixed':
    X, y = torch.cat([X, f['syn_X']]), torch.cat([y, f['syn_y']])
Xo, yo = PX[~in_mask, 0], Py[~in_mask]
D = PX.shape[-1]

class FlipDS(Dataset):
    def __init__(s, X, y): s.X, s.y = X, y
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return s.X[i, int(torch.randint(4, (1,)))], s.y[i]

head = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2))
if ST == 'Pretrain':
    ck = torch.load(START[BB].format(42 + K % 3), map_location='cpu', weights_only=False)
    sd = ({k[5:]: v for k, v in ck['model_state_dict'].items() if k.startswith('head.')} if BB == 'swin' else ck['head_state_dict'])
    head.load_state_dict(sd)
private = EPS != 'inf'
lr = 1e-3 if (private or ST == 'Pretrain') else 1e-2
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-8)
loader = DataLoader(FlipDS(X, y), batch_size=128, shuffle=True, num_workers=0)
pe = None
if private:
    from opacus import PrivacyEngine
    pe = PrivacyEngine(accountant='rdp', secure_mode=False)
    head, opt, loader = pe.make_private_with_epsilon(module=head, optimizer=opt, data_loader=loader, epochs=300,
                                                     target_epsilon=float(EPS), target_delta=1e-4, max_grad_norm=1.0)
lo, hi = (0.75 * float(EPS), 1.05 * float(EPS)) if private else (None, None)
plain = lambda: head._module if pe else head

@torch.no_grad()
def evaluate():
    h = plain(); h.eval(); z = h(Xo)
    return crit(z, yo).item(), average_precision_score((yo.numpy() == 1).astype(int), torch.softmax(z, 1)[:, 1].numpy())

best = {'ap': -1.0, 'loss': float('inf'), 'epoch': None, 'state': None, 'eps': None}
t0 = time.time()
for ep in range(300):
    head.train()
    for xb, yb in loader:
        opt.zero_grad(); crit(head(xb), yb).backward(); opt.step()
    vl, ap = evaluate()
    e = pe.get_epsilon(delta=1e-4) if pe else None
    ok = True if not pe else lo <= e <= hi
    if ok and (ap > best['ap'] or (ap == best['ap'] and vl < best['loss'])):
        best = {'ap': ap, 'loss': vl, 'epoch': ep, 'eps': e, 'state': {k: v.detach().clone() for k, v in plain().state_dict().items()}}
assert best['state'] is not None, 'no eligible checkpoint'
h = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2)); h.load_state_dict(best['state']); h.eval()
with torch.no_grad():
    logits = h(PX[:, 0]).numpy().astype(np.float32)
np.savez_compressed(out, logits=logits, in_mask=in_mask, labels=Py.numpy(), selected_epoch=best['epoch'],
                    selected_eps=np.nan if best['eps'] is None else best['eps'], out_ap=best['ap'],
                    full_eps=np.nan if not pe else pe.get_epsilon(delta=1e-4), n_train=len(y), lr=lr, seconds=time.time() - t0)
print(f'{out.name} epoch {best["epoch"]} outAP {best["ap"]:.3f} eps {best["eps"]} N {len(y)} {time.time() - t0:.0f}s', flush=True)
