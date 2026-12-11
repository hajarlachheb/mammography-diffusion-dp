#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 277315b8c024267c1166f667640d60ce92849059f8aaae6782d6f74672260713
"""List the seed 45-51 target runs of the main table (paths follow locate() in classification/r2_analyze.py, LR 1e-3)
and write lira/targets_extra.tsv: backbone, epsilon, strategy, seed, run_dir, checkpoint file."""
import os, sys
from pathlib import Path
M = Path(sys.argv[1])
ROOTS = ['$MDP_RESULTS', '$MDP_WORKSPACE/results', '$MDP_LEGACY_RESULTS']

def find(rel):
    for r in ROOTS:
        p = Path(r) / rel
        if p.is_dir(): return p
    return None

rows, missing = [], []
for s in range(45, 52):
    for bb in ('swin', 'dino'):
        cands = []
        for st, tag in (('Real', 'Real'), ('Mixed', 'Mixed'), ('Pretrain', 'SynPre')):
            cands.append(('0.1', st, f'midl_supervisor_additions_20261120/eps01_runs/{bb}_{tag}_eps0.1_lr0.001_seed{s}'))
        cands.append(('1', 'Pretrain', f'reviewer_q345_20261126/q3/{bb}_CCNETPre_eps1_lr0.001_seed{s}'))
        for st in ('Real', 'Mixed'):
            cands.append(('1', st, f'paper_final/eps1_followup/swin_runs/{st}_eps1_lr1e-3_seed{s}' if bb == 'swin'
                          else f'reviewer2_20261126/item7/dino_{st}_eps1_lr0.001_seed{s}'))
            if bb == 'swin':
                cands.append(('6', st, f'paper_final/lr_tuning_extension/swin_runs/{st}_eps6_lr1e-3_seed{s}'))
        for eps, st, rel in cands:
            d = find(rel)
            if d is None: missing.append(rel); continue
            ck = d / ('best_model.pth' if bb == 'swin' else 'best_head.pth')
            if not ck.exists():
                pth = sorted(d.glob('*.pth')); missing.append(f'{rel} (no default checkpoint; found {[p.name for p in pth]})'); continue
            rows.append((bb, eps, st, str(s), str(d), ck.name))
with open(M / 'lira' / 'targets_extra.tsv', 'w') as f:
    for r in rows: f.write('\t'.join(r) + '\n')
print(len(rows), 'extra targets;', len(missing), 'missing')
for m in missing: print('MISSING', m)
