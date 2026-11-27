#!/usr/bin/env python3
"""Lane R3a filler (user decision 2026-11-13): 3,000 non-synthetic mass patches from VinDr-Mammo (public, on the server), 1,500 / 1,500.
Source: every finding whose categories include 'Mass' (1,226 boxes); label proxy: finding BI-RADS 3 -> benign (is_benign_true),
BI-RADS 4 / 5 -> malignant (is_benign_false). VinDr-Mammo has no pathology labels. 1,500 per class by taking 2 crops of every mass and
a 3rd crop of a random subset (numpy default_rng(20261114)); crops of one mass differ by context margin and centre jitter.
Patch: square in ORIGINAL pixel space centred on the box (+ jitter up to 10 % of the side), side = max(w, h) * (1 + m), m ~ U[0.2, 0.6],
shifted to stay inside the image; read from the server's 912 x 1520 breast-cropped PNG via the resized_* box coordinates (the PNG's
anisotropic scaling is undone by cropping the matching rectangle); resized to 128 x 128 (LANCZOS), 8-bit grey PNG = the format of the
CBIS-DDSM patches. The training pipeline then resizes to 224 as for every other record.
Training folder r3a_train = 1,104 real CBIS-DDSM train patches (same symlinks as real_train) + the 3,000 filler patches."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import os, json, hashlib, csv
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
V = Path(str(MDP.PUBLIC_DATA) + '/VinDr-mammo'); R = Path(str(MDP.RESULTS) + '/paper_final/eps1_reviewer_controls')
REAL = Path(str(MDP.DATA) + '/clean_richard_stage1_v1/real_train'); OUT = R / 'data/r3a_train'; FILL = R / 'data/r3a_filler_patches'
d = pd.read_csv(V / 'vindr_detection_v1_folds.csv', low_memory=False)
m = d[d.finding_categories.astype(str).str.contains('Mass') & d.resized_xmin.notna()].reset_index(drop=True)
assert len(m) == 1226, len(m)
# the server's resized_* boxes are invalid for a few masses (clipped at the breast-crop border / inverted); those masses are excluded
_sx = (m.resized_xmax - m.resized_xmin) / (m.xmax - m.xmin); _sy = (m.resized_ymax - m.resized_ymin) / (m.ymax - m.ymin)
_ok = _sx.between(0.4, 1.6) & _sy.between(0.35, 1.2) & (m.resized_xmin >= 0) & (m.resized_ymin >= 0) & (m.resized_xmax <= 912) & (m.resized_ymax <= 1520)
N_ALL = len(m); N_BAD = int((~_ok).sum()); m = m[_ok].reset_index(drop=True)
m['cls'] = m.finding_birads.map({'BI-RADS 3': 'is_benign_true', 'BI-RADS 4': 'is_benign_false', 'BI-RADS 5': 'is_benign_false'}); assert m.cls.notna().all()
rng = np.random.default_rng(20261114); plan = []
for c in ('is_benign_false', 'is_benign_true'):
    idx = m.index[m.cls == c].to_numpy(); extra = set(rng.choice(idx, 1500 - 2 * len(idx), replace=False).tolist())
    assert 0 <= 1500 - 2 * len(idx) <= len(idx)
    plan += [(i, k) for i in idx for k in range(3 if i in extra else 2)]
man = []
for c in ('is_benign_false', 'is_benign_true'):
    (FILL / c).mkdir(parents=True, exist_ok=True); (OUT / c).mkdir(parents=True, exist_ok=True)
cache = {}
for i, k in plan:
    r = m.loc[i]; p = V / 'images_png' / r.patient_id / r.image_id
    if str(p) not in cache:
        cache.clear(); cache[str(p)] = Image.open(p).convert('L')
    im = cache[str(p)]; W, H = im.size
    sx = (r.resized_xmax - r.resized_xmin) / (r.xmax - r.xmin); sy = (r.resized_ymax - r.resized_ymin) / (r.ymax - r.ymin)
    cx, cy = (r.resized_xmin + r.resized_xmax) / 2 / sx, (r.resized_ymin + r.resized_ymax) / 2 / sy          # centre in original-scale units of the PNG frame
    Wo, Ho = W / sx, H / sy
    side = max(r.xmax - r.xmin, r.ymax - r.ymin) * (1 + rng.uniform(0.2, 0.6)); side = min(side, Wo, Ho)
    cx += rng.uniform(-0.1, 0.1) * side; cy += rng.uniform(-0.1, 0.1) * side
    x0 = min(max(cx - side / 2, 0), Wo - side); y0 = min(max(cy - side / 2, 0), Ho - side)
    box = (x0 * sx, y0 * sy, (x0 + side) * sx, (y0 + side) * sy)
    patch = im.resize((128, 128), Image.Resampling.LANCZOS, box=box)
    name = f"filler__vindr_{hashlib.sha256((r.image_id + str(i)).encode()).hexdigest()[:12]}_c{k}.png"
    patch.save(FILL / r.cls / name)
    if not (OUT / r.cls / name).exists():
        os.symlink(FILL / r.cls / name, OUT / r.cls / name)
    man.append({'file': name, 'class': r.cls, 'vindr_study': r.patient_id, 'vindr_image': r.image_id, 'finding_birads': r.finding_birads, 'crop': k, 'side_orig_px': round(side, 1),
                'vindr_split': r.split})
for c in ('is_benign_false', 'is_benign_true'):
    for f in sorted(os.listdir(REAL / c)):
        if not (OUT / c / f).exists():
            os.symlink(os.path.realpath(REAL / c / f), OUT / c / f)
pd.DataFrame(man).to_csv(R / 'private/R3A_FILLER_MANIFEST_PRIVATE.csv', index=False)
mm = pd.DataFrame(man)
summ = {'source': 'VinDr-Mammo (public download), findings with category Mass',
        'not_used': 'no BCDR image, no CBIS-DDSM / DDSM image of any split', 'labels': 'proxy from finding BI-RADS: 3 -> benign, 4 / 5 -> malignant; VinDr-Mammo has no pathology labels',
        'n_mass_boxes_annotated': N_ALL, 'n_excluded_invalid_resized_box': N_BAD, 'n_mass_boxes_used': int(len(m)), 'n_studies': int(m.patient_id.nunique()), 'boxes_by_birads': m.finding_birads.value_counts().to_dict(),
        'filler_patches': {'malignant(is_benign_false)': int((mm['class'] == 'is_benign_false').sum()), 'benign(is_benign_true)': int((mm['class'] == 'is_benign_true').sum())},
        'mean_crops_per_mass': {c: 1500 / int((m.cls == c).sum()) for c in ('is_benign_false', 'is_benign_true')},
        'crop_side_orig_px_median': float(mm.side_orig_px.median()),
        'preprocessing': 'square lesion-centred crop (context margin 20-60 %, centre jitter <= 10 %), resized to 128 x 128 LANCZOS, 8-bit grey PNG; trainer resizes to 224 (same transform as all records)',
        'caveats': ['several crops per mass: records of one mass are correlated', 'BI-RADS proxy labels, not pathology',
                    'source PNGs are 912 x 1520 downsampled breast crops, so the patches are softer than CBIS-DDSM patches'],
        'pool': {'n': sum(len(os.listdir(OUT / c)) for c in ('is_benign_false', 'is_benign_true')), 'malignant': len(os.listdir(OUT / 'is_benign_false')), 'benign': len(os.listdir(OUT / 'is_benign_true'))}}
json.dump(summ, open(R / 'private/R3A_FILLER_SUMMARY.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
