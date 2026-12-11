#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: cbc29625c5502e0cd3bc9f3679a8b1b7d6e2624a8b466b2c372ffabd5f7890b1
"""Checkpoint study (Richard's MIA-vs-utility plot): train one head with the paper recipe and save its logits at
epochs 5, 15, 50, 100, 200 and 300 (no checkpoint selection).

Usage: ckpt_run.py MIADIR BACKBONE EPS STRATEGY ROLE K
  ROLE = target: trained on the 1,104 training patches, torch seed K (42-44); Pretrain starts from the Syn head of seed K.
  ROLE = shadow: trained on random half K of the 1,296-patch pool (same halves as lira_shadow.py), torch seed 1000+K;
         Pretrain starts from the Syn head of seed 42 + K % 3.
Recipe as lira_shadow.py: head Linear(D, D/2)-LeakyReLU(0.2)-Linear(D/2, 2), AdamW (wd 1e-8), label smoothing 0.1,
batch 128, flip variant per draw, 300 epochs; DP via Opacus make_private_with_epsilon calibrated for the full 300 epochs
(delta 1e-4, clip 1.0, Poisson sampling), so a checkpoint at epoch e has spent less than the target epsilon (saved).
LR 1e-3 private and Pretrain, 1e-2 non-private Real and Mixed. Mixed adds the 3,000 CC-NET patches.
Output: logits (variant 0) of the pool and of the CBIS-DDSM and BCDR test sets at each saved epoch."""
import os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset

M, BB, EPS, ST, ROLE, K = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
OUTD = M / os.environ.get('CKPT_DIR', 'ckpt_study') / ('targets' if ROLE == 'target' else 'shadows'); OUTD.mkdir(parents=True, exist_ok=True)
out = OUTD / f'{BB}_eps{EPS}_{ST}_{ROLE}{K:02d}.npz'
if out.exists(): sys.exit(0)
SAVE = tuple(int(e) for e in os.environ.get('CKPT_SAVE', '5,15,50,100,200,300').split(','))
torch.set_num_threads(2)
seed = K if ROLE == 'target' else 1000 + K
np.random.seed(seed); torch.manual_seed(seed)
RES = '$MDP_RESULTS'; WS = '$MDP_WORKSPACE'
START = {'swin': RES + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{}/best_model.pth',
         'dino': WS + '/analysis/table1_completion_study_20261114/runs/dino_SynNP_epsnone_lr0.001_seed{}/best_head.pth'}

f = torch.load(M / 'lira' / f'features_{BB}.pt', map_location='cpu', weights_only=False)
tf = torch.load(M / 'lira' / f'test_features_{BB}.pt', map_location='cpu', weights_only=False)
PX, Py = f['pool_X'], f['pool_y']; N0 = len(Py)
if ROLE == 'target':
    in_mask = f['pool_member'].numpy().astype(bool)
else:
    perm = np.random.default_rng(10_000 + K).permutation(N0); in_mask = np.zeros(N0, bool); in_mask[perm[:N0 // 2]] = True
X, y = PX[in_mask], Py[in_mask]
if ST == 'Mixed':
    X, y = torch.cat([X, f['syn_X']]), torch.cat([y, f['syn_y']])
D = PX.shape[-1]

class FlipDS(Dataset):
    def __init__(s, X, y): s.X, s.y = X, y
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return s.X[i, int(torch.randint(4, (1,)))], s.y[i]

head = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2))
if ST == 'Pretrain':
    ck = torch.load(START[BB].format(K if ROLE == 'target' else 42 + K % 3), map_location='cpu', weights_only=False)
    head.load_state_dict({k[5:]: v for k, v in ck['model_state_dict'].items() if k.startswith('head.')} if BB == 'swin' else ck['head_state_dict'])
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
plain = lambda: head._module if pe else head
LP, LC, LB, ES = [], [], [], []
t0 = time.time()
for ep in range(1, 301):
    head.train()
    for xb, yb in loader:
        opt.zero_grad(); crit(head(xb), yb).backward(); opt.step()
    if ep in SAVE:
        h = plain(); h.eval()
        with torch.no_grad():
            LP.append(h(PX[:, 0]).numpy()); LC.append(h(tf['cbis_X']).numpy()); LB.append(h(tf['bcdr_X']).numpy())
        ES.append(pe.get_epsilon(delta=1e-4) if pe else np.inf)
        if ep == max(SAVE): break
np.savez_compressed(out, epochs=np.array(SAVE), logits_pool=np.stack(LP).astype(np.float32), logits_cbis=np.stack(LC).astype(np.float32),
                    logits_bcdr=np.stack(LB).astype(np.float32), eps_spent=np.array(ES), in_mask=in_mask, pool_y=Py.numpy(),
                    cbis_y=tf['cbis_y'].numpy(), bcdr_y=tf['bcdr_y'].numpy(), n_train=len(y), lr=lr, seconds=time.time() - t0)
print(f'{out.name} eps_spent {np.round(ES, 3).tolist()} N {len(y)} {time.time() - t0:.0f}s', flush=True)
