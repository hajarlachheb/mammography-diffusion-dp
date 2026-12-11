#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 930a11462b72fcaa9959b1ea442490daf3b42a05e4036ce2e357b41eab0f29ac
"""Link the 1,296 pool patches (1,104 training members + 192 validation non-members) to CBIS-DDSM mass metadata.
Patch name: ..._P_<id>_image<UID-digits>_mass<k>_is_benign_<b>.png. The UID digits equal one dotted component of the
row's 'image file path'. One image can hold several masses: rows of that image are kept only if the attribute agrees.
Output: mia_20261209/meta/POOL_METADATA.csv (pool index, name, member, label, attributes, link status)."""
import csv, re, sys
from collections import defaultdict
from pathlib import Path
import torch
M = Path(sys.argv[1]); OUT = M / 'meta'; OUT.mkdir(exist_ok=True)
CSV = '$MDP_LEGACY_RESULTS/ddsm_bcdr_site_audit_controlled_v1/cbis_ddsm_metadata/mass_case_description_train_set.csv'
ATTR = ['breast_density', 'mass shape', 'mass margins', 'assessment', 'subtlety', 'pathology']
rows = list(csv.DictReader(open(CSV)))
by_uid = defaultdict(list)
for r in rows:
    for part in r['image file path'].split('/'):
        for comp in part.split('.'):
            if len(comp) >= 20: by_uid[(r['patient_id'], comp)].append(r)
f = torch.load(M / 'lira' / 'features_dino.pt', map_location='cpu', weights_only=False)
names, y, mem = f['pool_names'], f['pool_y'].tolist(), f['pool_member'].tolist()
out, stat = [], defaultdict(int)
for i, n in enumerate(names):
    m = re.search(r'(P_\d+)_image(\d+)_mass\d+', n)
    rs = by_uid.get((m.group(1), m.group(2)), []) if m else []
    rec = {'pool_index': i, 'name': n, 'member': int(mem[i]), 'label_benign': int(y[i]) if False else '', 'n_rows': len(rs)}
    for a in ATTR:
        vals = {r[a].strip() for r in rs}
        rec[a] = vals.pop() if len(vals) == 1 else ('' if not vals else 'AMBIGUOUS')
    stat['linked' if rs else 'unlinked'] += 1
    if len(rs) > 1: stat['multi_mass_image'] += 1
    out.append(rec)
with open(OUT / 'POOL_METADATA.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
print(dict(stat))
for a in ATTR:
    c = defaultdict(lambda: [0, 0])
    for r in out: c[r[a]][r['member']] += 1
    print(a, {k: f'{v[1]}m/{v[0]}nm' for k, v in sorted(c.items())})
