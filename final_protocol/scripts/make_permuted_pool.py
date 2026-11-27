#!/usr/bin/env python3
"""Reconstruction of the (absent on this server) Overleaf planned_controls/make_permuted_pool.py.

Builds symlink ImageFolders from the ACCEPTED Stage-1 manifest (sha 2bbf346b...) without touching originals:
  cperm_train   : 1,104 real (original labels) + 3,000 CC-NET with a fixed label permutation (1,500/1,500 kept)
  synonly_train : 3,000 CC-NET with original labels
Permutation: numpy default_rng(PERM_SEED).permutation over the 3,000 synthetic labels sorted by filename.
Writes manifests (no patient IDs for synthetic; real rows copied from the accepted manifest) + summary JSON.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import csv, json, hashlib, os, sys
from pathlib import Path
import numpy as np

MANIFEST = Path(str(MDP.DATA) + '/clean_richard_stage1_v1/manifest.csv')
EXPECT = '2bbf346b137b56adf89e0a772e4a15fe9825ff9287e173b92c660a780c1ecbf7'
OUT = Path(sys.argv[1]); MAN_OUT = Path(sys.argv[2])
PERM_SEED = 20261109

assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == EXPECT
rows = list(csv.DictReader(open(MANIFEST)))
real = [r for r in rows if r['split'] == 'realsyn_train' and r['source'] == 'real']
syn = sorted([r for r in rows if r['split'] == 'realsyn_train' and r['source'] == 'syn'], key=lambda r: r['link'])
assert len(real) == 1104 and len(syn) == 3000
orig = np.array([r['class'] for r in syn])
perm = np.random.default_rng(PERM_SEED).permutation(len(syn))
new = orig[perm]
assert (new == 'is_benign_true').sum() == 1500 and (new == 'is_benign_false').sum() == 1500

def mk(folder, items):
    for c in ('is_benign_false', 'is_benign_true'):
        (OUT / folder / c).mkdir(parents=True, exist_ok=False)
    for name, cls, target in items:
        assert Path(target).is_file(), target
        os.symlink(target, OUT / folder / cls / name)

out_rows = []
items = []
for r in real:
    items.append((Path(r['link']).name, r['class'], r['target']))
    out_rows.append({'pool': 'cperm_train', 'source': 'real', 'name': Path(r['link']).name, 'original_class': r['class'], 'assigned_class': r['class'], 'target': r['target'], 'sha256': r['sha256']})
for r, c in zip(syn, new):
    items.append((Path(r['link']).name, c, r['target']))
    out_rows.append({'pool': 'cperm_train', 'source': 'syn', 'name': Path(r['link']).name, 'original_class': r['class'], 'assigned_class': c, 'target': r['target'], 'sha256': r['sha256']})
mk('cperm_train', items)
items2 = []
for r in syn:
    items2.append((Path(r['link']).name, r['class'], r['target']))
    out_rows.append({'pool': 'synonly_train', 'source': 'syn', 'name': Path(r['link']).name, 'original_class': r['class'], 'assigned_class': r['class'], 'target': r['target'], 'sha256': r['sha256']})
mk('synonly_train', items2)

# synthetic-only manifest is safe to export; the real rows contain CBIS filenames incl. patient IDs -> private copy only
with open(MAN_OUT / 'permuted_pool_manifest_PRIVATE.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
with open(MAN_OUT / 'synthetic_label_permutation.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['synthetic_file', 'sha256', 'original_class', 'permuted_class'])
    for r, c in zip(syn, new):
        w.writerow([Path(r['target']).name, r['sha256'], r['class'], c])
agree = int((new == orig).sum())
summary = {'perm_seed': PERM_SEED, 'rng': 'numpy.random.default_rng(seed).permutation', 'order': 'synthetic rows sorted by link path',
           'source_manifest': str(MANIFEST), 'source_manifest_sha256': EXPECT,
           'cperm_train': {'real': 1104, 'real_benign': sum(r['class'] == 'is_benign_true' for r in real), 'syn': 3000,
                           'syn_benign_after': int((new == 'is_benign_true').sum()), 'syn_malignant_after': int((new == 'is_benign_false').sum()),
                           'syn_labels_unchanged_by_permutation': agree, 'syn_labels_flipped': 3000 - agree},
           'synonly_train': {'syn': 3000, 'benign': int((orig == 'is_benign_true').sum())},
           'note': 'A uniform permutation of a balanced label vector leaves ~50% of labels equal to the original by chance; '
                   'the permuted labels are statistically independent of image content, not systematically inverted.'}
(MAN_OUT / 'permuted_pool_summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
