#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 028f98ec20ab34b05236e37fb790464dbf76a2de88219ca8477380b125fa2d68
"""Supervisor addition (2026-11-20): Figure-2 distributional comparisons.

Reuses the accepted Phase-C / reviewer-control implementation unchanged:
  * FID: pytorch-fid 0.3.0 InceptionV3 pool3 (2048-d), FID weights, RGB, CC-NET PIL-bilinear 128x128 ('harm128'),
    exact low-rank FID formula (fid_lowrank, copied verbatim from C1_fid_imagenet.py / fid_frd_bcdr.py).
  * FRD_v1: frd_score 1.0.1 compute_frd(frd_version='v1') fed cached per-image radiomics through the same
    compute_features monkeypatch as fid_frd_bcdr.py (z-score w.r.t. the FIRST set, FRD = log(d_F^2)).
  * Feature caches: the accepted, sha-pinned caches (inception 3e298b83..., frd 094729f4...).
  * n = 400 per side, R = 20 draws.
New (documented): every comparison in this script uses a class-balanced draw (200 benign + 200 malignant per side)
from a shared sampling plan, so FID and FRD_v1 are computed on the SAME images in each draw (the accepted runs used
separate, unstratified FID and FRD streams).

Modes:  plan (mame venv) | fid (mame venv, PYTHONPATH=pylib with pytorch_fid) | frd (mammo venv) | nn (mame venv)
"""
import csv, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np

ROOT = Path('$MDP_WORKSPACE/analysis/midl_supervisor_additions_20261120')
CACHE = Path('$MDP_RESULTS/midl_supervisor_additions_20261120/fig2_cache')
FIDC, FRDC = CACHE / 'inception_pool3_features.npz', CACHE / 'frd_v1_features.npz'
FID_SHA = '3e298b831ad9a457e366b41e5b5455e0ad3bf99ad0dcb924bcea360003ce00cc'
FRD_SHA = '094729f453a67864c70700bc54fed87dc76e1750f0f5428b2e9e0506987e7863'
import os
EXCLUDE = [x for x in os.environ.get('FIG2_EXCLUDE', '').split(',') if x]   # basenames removed from every pool (sensitivity runs only)
TAG = os.environ.get('FIG2_TAG', '')
OUT = ROOT / ('fig2_work' + TAG); MAN = ROOT / ('FIG2_SUBSET_MANIFESTS' + TAG)
N, R, PER_CLASS = 400, 20, 200
SEED_BASE = 2026112000          # seed of draw r of comparison c = SEED_BASE + 100*c + r (recorded per draw)
MODE = sys.argv[1]

# FID key -> FRD key (the FRD cache stores harm128 CC-NET under 'ccnet', as in fid_frd_bcdr.py FRDKEY)
FRDKEY = {'cbis_train': 'cbis_train', 'bcdr_test': 'bcdr_test', 'ccnet_harm128': 'ccnet', 'cbis_test': 'cbis_test', 'cbis_val': 'cbis_val'}

# (id, label, role, pool_A, pool_B, split)  -- pool_A is the FRD z-score reference (real first, as accepted)
COMPS = [
    (0, 'CC-NET vs Real CBIS-DDSM', 'retained (balanced re-draw)', 'cbis_train', 'ccnet_harm128', None),
    (1, 'CC-NET vs Real BCDR', 'retained (balanced re-draw)', 'bcdr_test', 'ccnet_harm128', None),
    (2, 'Real CBIS-DDSM A vs B', 'retained (balanced re-draw)', 'cbis_train', 'cbis_train', 'group'),
    (3, 'Real CBIS-DDSM vs Real BCDR', 'new A', 'cbis_train', 'bcdr_test', None),
    (4, 'CC-NET A vs B', 'new B', 'ccnet_harm128', 'ccnet_harm128', 'image'),
    (5, 'Real BCDR A vs B', 'new C', 'bcdr_test', 'bcdr_test', 'group'),
    (6, 'Real BCDR vs Real CBIS-DDSM (BCDR as FRD reference)', 'sensitivity of new A (FRD reference order)', 'bcdr_test', 'cbis_train', None),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def group_id(path):
    s = str(path)
    m = re.search(r'P_\d{5}', s)
    if m: return 'cbis:' + m.group(0)
    m = re.search(r'patientbcdr__(\d+)_', s)
    if m: return 'bcdr:' + m.group(1)          # accepted reconstructed numeric filename ID (not externally validated)
    return 'img:' + Path(s).name                # synthetic: each image is its own unit (dup groups merged below)


def fid_lowrank(a, b):  # verbatim from C1_fid_imagenet.py / fid_frd_bcdr.py
    xa, xb = a - a.mean(0), b - b.mean(0)
    sv = np.linalg.svd(xa @ xb.T, compute_uv=False) / np.sqrt((len(a) - 1) * (len(b) - 1))
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + (xa * xa).sum() / (len(a) - 1) + (xb * xb).sum() / (len(b) - 1) - 2 * sv.sum())


def load_paths():
    assert sha(FIDC) == FID_SHA and sha(FRDC) == FRD_SHA
    z = np.load(FIDC, allow_pickle=True)
    return z, {k[:-7]: [str(p) for p in z[k]] for k in z.files if k.endswith('__paths')}


# ------------------------------------------------------------------------------------------------ plan
def plan():
    OUT.mkdir(exist_ok=True); MAN.mkdir(exist_ok=True)
    z, P = load_paths()
    pools = {}
    from PIL import Image
    integrity = {}
    for k in ['cbis_train', 'bcdr_test', 'ccnet_harm128']:
        rows = []
        for ci, p in enumerate(P[k]):
            if Path(p).name in EXCLUDE: continue
            im = Image.open(p); arr = np.asarray(im.convert('L') if k != 'ccnet_harm128' else im)
            rows.append({'cache_index': ci, 'path': p, 'benign': 'is_benign_true' in p, 'group': group_id(p), 'file_sha256': sha(p),
                         'pixel_sha256': hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest(), 'size': im.size, 'mode': im.mode})
        pools[k] = rows
        fh = [r['file_sha256'] for r in rows]; ph = [r['pixel_sha256'] for r in rows]
        integrity[k] = {'n': len(rows), 'n_benign': sum(r['benign'] for r in rows), 'n_malignant': sum(not r['benign'] for r in rows),
                        'n_groups': len({r['group'] for r in rows}), 'duplicate_file_hash_excess': len(fh) - len(set(fh)),
                        'duplicate_pixel_hash_excess': len(ph) - len(set(ph)),
                        'sizes_modes': sorted({f"{r['size']}|{r['mode']}" for r in rows})}
    # cross-pool exact overlap
    for a in pools:
        for b in pools:
            if a < b:
                integrity[f'pixel_hash_overlap_{a}__{b}'] = len({r['pixel_sha256'] for r in pools[a]} & {r['pixel_sha256'] for r in pools[b]})
    # CC-NET: merge exact pixel duplicates into one unit so A/B can never share image content
    cc = pools['ccnet_harm128']; first = {}
    for r in cc:
        r['unit'] = first.setdefault(r['pixel_sha256'], r['group'])
    for k in ['cbis_train', 'bcdr_test']:
        for r in pools[k]: r['unit'] = r['group']
    # groups containing both classes (affects class-balanced group splitting; reported only)
    for k in ['cbis_train', 'bcdr_test']:
        g = {}
        for r in pools[k]: g.setdefault(r['group'], set()).add(r['benign'])
        integrity[k]['groups_with_both_classes'] = sum(len(v) == 2 for v in g.values())
        sizes = np.bincount(np.unique([r['group'] for r in pools[k]], return_inverse=True)[1])
        integrity[k]['images_per_group_min_median_max'] = [int(sizes.min()), float(np.median(sizes)), int(sizes.max())]
    json.dump(integrity, open(OUT / 'POOL_INTEGRITY.json', 'w'), indent=1)

    def balanced(rng, rows, mask):
        idx = np.flatnonzero(mask); ben = idx[[rows[i]['benign'] for i in idx]]; mal = idx[[not rows[i]['benign'] for i in idx]]
        if len(ben) < PER_CLASS or len(mal) < PER_CLASS: return None
        return np.concatenate([rng.choice(ben, PER_CLASS, replace=False), rng.choice(mal, PER_CLASS, replace=False)])

    def split(rng, rows, how):
        units = np.array([r['unit'] for r in rows]); ben = np.array([r['benign'] for r in rows])
        if how == 'group':     # accepted A/B procedure: permute unique patients/groups, halves; redrawn per repeat
            up = rng.permutation(np.unique(units)); a = np.isin(units, up[: len(up) // 2]); return a, ~a
        # image split stratified by class (units = pixel-duplicate groups, all singletons if no duplicates)
        a = np.zeros(len(rows), bool)
        for cls in (True, False):
            u = rng.permutation(np.unique(units[ben == cls])); a |= np.isin(units, u[: len(u) // 2]) & (ben == cls)
        return a, ~a

    plan_rows, feas = [], {}
    for cid, label, role, ka, kb, how in COMPS:
        attempts_total = 0
        for r in range(R):
            seed = SEED_BASE + 100 * cid + r; rng = np.random.default_rng(seed); att = 0
            while True:
                att += 1
                if how:
                    mA, mB = split(rng, pools[ka], how)
                else:
                    mA, mB = np.ones(len(pools[ka]), bool), np.ones(len(pools[kb]), bool)
                ia = balanced(rng, pools[ka], mA); ib = balanced(rng, pools[kb], mB)
                if ia is not None and ib is not None: break
                assert att < 1000, (label, 'no feasible balanced split in 1000 attempts')
            attempts_total += att
            A = [pools[ka][i] for i in ia]; B = [pools[kb][i] for i in ib]
            if ka == kb:   # A/B checks: no image, no pixel content, no group overlap
                assert not set(ia) & set(ib)
                assert not {x['pixel_sha256'] for x in A} & {x['pixel_sha256'] for x in B}
                assert not {x['unit'] for x in A} & {x['unit'] for x in B}
            for side, rows_, idx in (('A', A, ia), ('B', B, ib)):
                for x, i in zip(rows_, idx):
                    plan_rows.append({'comparison_id': cid, 'comparison': label, 'draw': r, 'seed': seed, 'split_attempts': att,
                                      'side': side, 'pool': ka if side == 'A' else kb, 'pool_index': int(x['cache_index']),
                                      'relative_path': x['path'].replace('$MDP_DATA/', ''),
                                      'class': 'benign' if x['benign'] else 'malignant', 'group': x['group'],
                                      'file_sha256': x['file_sha256']})
        feas[label] = {'draws': R, 'mean_split_attempts': attempts_total / R, 'n_per_side': N, 'per_class': PER_CLASS}
    for cid, label, *_ in COMPS:
        fn = MAN / f'comparison_{cid}_{re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")}.csv'
        with open(fn, 'w', newline='') as f:
            rows_ = [x for x in plan_rows if x['comparison_id'] == cid]
            w = csv.DictWriter(f, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
    json.dump({'comparisons': [dict(zip(['id', 'label', 'role', 'pool_A_frd_reference', 'pool_B', 'split'], c)) for c in COMPS],
               'seed_rule': 'seed = 2026112000 + 100*comparison_id + draw; numpy default_rng(seed); split first (if any), then 200/200 per side',
               'feasibility': feas, 'n_per_side': N, 'draws': R}, open(MAN / 'SAMPLING_PLAN.json', 'w'), indent=1)
    json.dump({'excluded_basenames': EXCLUDE}, open(MAN / 'EXCLUSIONS.json', 'w'), indent=1)
    print(json.dumps(integrity, indent=1)); print(json.dumps(feas, indent=1))


def read_plan():
    out = {}
    for fn in sorted(MAN.glob('comparison_*.csv')):
        for x in csv.DictReader(open(fn)):
            out.setdefault((int(x['comparison_id']), int(x['draw'])), {'A': [], 'B': [], 'pool': {}, 'seed': int(x['seed'])})
            d = out[(int(x['comparison_id']), int(x['draw']))]; d[x['side']].append(int(x['pool_index'])); d['pool'][x['side']] = x['pool']
    return out


# ------------------------------------------------------------------------------------------------ FID
def run_fid():
    import types
    from scipy import linalg as _linalg
    from pytorch_fid import fid_score as _fs
    from pytorch_fid.fid_score import calculate_frechet_distance
    def _sqrtm(a, disp=True):
        s = _linalg.sqrtm(a); return s if disp else (s, float(np.linalg.norm(s @ s - a) / max(np.linalg.norm(a), 1e-300)))
    _fs.linalg = types.SimpleNamespace(**{k: getattr(_linalg, k) for k in dir(_linalg) if not k.startswith('_')}); _fs.linalg.sqrtm = _sqrtm
    z, P = load_paths(); F = {k: z[k] for k in z.files if not k.endswith('__paths')}
    ctrl = {}
    # (1) reproduction gate: replay fid_frd_bcdr.py's first comparison (CC-NET harm128 vs BCDR, seed 20261109, unstratified)
    rng = np.random.default_rng(20261109); v = []
    for _ in range(R):
        ia = rng.choice(np.arange(3000), N, replace=False); ib = rng.choice(np.arange(1106), N, replace=False)
        v.append(fid_lowrank(F['ccnet_harm128'][ia], F['bcdr_test'][ib]))
    v = np.array(v)
    ctrl['repro_ccnet_vs_bcdr_fid'] = {'mean': v.mean(), 'sd': v.std(ddof=1), 'accepted_rounded': [94.14, 2.74],
                                       'PASS': round(v.mean(), 2) == 94.14 and round(v.std(ddof=1), 2) == 2.74}
    # (2) low-rank formula vs pytorch-fid on the first planned draw of every comparison
    plan_ = read_plan(); rel = []
    for (cid, r), d in sorted(plan_.items()):
        if r == 0:
            a, b = F[d['pool']['A']][d['A']], F[d['pool']['B']][d['B']]
            ref = calculate_frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))
            rel.append(abs(fid_lowrank(a, b) - ref) / abs(ref))
    ctrl['lowrank_vs_pytorch_fid_max_rel'] = max(rel); ctrl['lowrank_PASS'] = max(rel) < 1e-4
    # (3) cache freshness: re-extract 24 images per pool with the accepted extractor and compare to the cache
    sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_final_experiment_preparation_v1/scripts')
    import torch; torch.set_num_threads(8)
    from C1_fid_imagenet import extract
    fr = {}
    for k, harm in [('cbis_train', False), ('bcdr_test', False), ('ccnet_harm128', True)]:
        idx = np.random.default_rng(7).choice(len(P[k]), 24, replace=False)
        f = extract([Path(P[k][i]) for i in idx], harm128=harm)
        fr[k] = float(np.abs(f - F[k][idx]).max())
    ctrl['cache_vs_fresh_extraction_max_abs'] = fr; ctrl['cache_fresh_PASS'] = max(fr.values()) < 1e-3
    print(json.dumps(ctrl, indent=1, default=float), flush=True)
    assert ctrl['repro_ccnet_vs_bcdr_fid']['PASS'] and ctrl['lowrank_PASS'] and ctrl['cache_fresh_PASS'], ctrl
    rows = [{'comparison_id': cid, 'draw': r, 'seed': d['seed'], 'fid': fid_lowrank(F[d['pool']['A']][d['A']], F[d['pool']['B']][d['B']])}
            for (cid, r), d in sorted(plan_.items())]
    with open(OUT / 'FID_PER_DRAW.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(ctrl, open(OUT / 'FID_CONTROLS.json', 'w'), indent=1, default=float)


# ------------------------------------------------------------------------------------------------ FRD
def run_frd():
    import frd_score
    from frd_score import frd
    load_paths(); y = np.load(FRDC, allow_pickle=True)
    names = list(y['__names']); G = {k: y[k] for k in y.files if k != '__names'}
    real_cf = frd.compute_features
    PROBE = sorted(Path('$MDP_DATA/bcdr/test/is_benign_true').glob('*.png'))[0]

    def frd_v1(a, b):  # verbatim logic from fid_frd_bcdr.py (a = z-score reference)
        pool = {f'a{i}': r for i, r in enumerate(a)}; pool.update({f'b{i}': r for i, r in enumerate(b)})
        def cf(files, feature_extractor, masks=None, resize_size=None, verbose=False, num_workers=None, frd_version='v1'):
            rows = [pool[str(f)] for f in files]; d = dict(zip(names, rows[0]))
            return np.asarray(rows), [d] * len(rows), [None] * len(rows)
        frd.compute_features = cf
        _real_det = frd._detect_image_dimensionality
        frd._detect_image_dimensionality = lambda files: _real_det([PROBE])
        try:
            return float(frd_score.compute_frd([[f'a{i}' for i in range(len(a))], [f'b{i}' for i in range(len(b))]], frd_version='v1', num_workers=1))
        finally:
            frd.compute_features = real_cf; frd._detect_image_dimensionality = _real_det

    ctrl = {'frd_score_version': getattr(frd_score, '__version__', 'unknown')}
    c = frd_v1(G['cbis_val'], G['cbis_test']); ctrl['cached_val_vs_test'] = c; ctrl['matches_stored_C2_PASS'] = abs(c - 7.552130471022338) < 1e-4
    rng = np.random.default_rng(20261109); v = []
    for _ in range(R):   # replay fid_frd_bcdr.py comparison 1 FRD stream: BCDR first (reference)
        ia = rng.choice(np.arange(3000), N, replace=False); ib = rng.choice(np.arange(1106), N, replace=False)
        v.append(frd_v1(G['bcdr_test'][ib], G['ccnet'][ia]))
    v = np.array(v)
    ctrl['repro_ccnet_vs_bcdr_frd'] = {'mean': v.mean(), 'sd': v.std(ddof=1), 'accepted_rounded': [7.056, 0.744],
                                       'PASS': round(v.mean(), 3) == 7.056 and round(v.std(ddof=1), 3) == 0.744}
    print(json.dumps(ctrl, indent=1, default=float), flush=True)
    assert ctrl['matches_stored_C2_PASS'] and ctrl['repro_ccnet_vs_bcdr_frd']['PASS'], ctrl
    rows = []
    for (cid, r), d in sorted(read_plan().items()):
        val = frd_v1(G[FRDKEY[d['pool']['A']]][d['A']], G[FRDKEY[d['pool']['B']]][d['B']])
        assert np.isfinite(val), (cid, r, val)
        rows.append({'comparison_id': cid, 'draw': r, 'seed': d['seed'], 'frd_v1': val})
    with open(OUT / 'FRD_PER_DRAW.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(ctrl, open(OUT / 'FRD_CONTROLS.json', 'w'), indent=1, default=float)


# ------------------------------------------------------------------------------------------------ NN diversity
def run_nn():
    """Separate from FID/FRD: within-class nearest-neighbour distances in Inception pool3 space at matched n,
    plus near-duplicate counts. Describes spread of a finite sample; not a measure of full generator diversity."""
    z, P = load_paths(); F = {k: z[k] for k in z.files if not k.endswith('__paths')}
    lab = {k: np.array(['is_benign_true' in p for p in P[k]]) for k in P}
    out, per = {}, []
    n_cls = 450  # <= smallest class among CBIS train (525 mal), BCDR (486 mal), CC-NET (1500)
    for k in ['cbis_train', 'bcdr_test', 'ccnet_harm128']:
        for cls_name, cls in (('benign', True), ('malignant', False)):
            idx_all = np.flatnonzero(lab[k] == cls)
            for r in range(R):
                idx = np.random.default_rng(SEED_BASE + 9000 + r).choice(idx_all, n_cls, replace=False)
                X = F[k][idx]; sq = (X * X).sum(1); D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)); np.fill_diagonal(D, np.inf)
                nn = D.min(1)
                per.append({'pool': k, 'class': cls_name, 'draw': r, 'n': n_cls, 'median_nn_l2': float(np.median(nn)), 'p5_nn_l2': float(np.percentile(nn, 5)),
                            'min_nn_l2': float(nn.min())})
    # near-duplicates across the full pools: pairs closer than the 1st percentile of real CBIS within-class NN distances
    def full_nn(k):
        res = []
        for cls in (True, False):
            X = F[k][lab[k] == cls]; sq = (X * X).sum(1); D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)); np.fill_diagonal(D, np.inf)
            res.append(D.min(1))
        return np.concatenate(res)
    nn_real = full_nn('cbis_train'); thr = float(np.percentile(nn_real, 1))
    for k in ['cbis_train', 'bcdr_test', 'ccnet_harm128']:
        nn = full_nn(k)
        out[k] = {'n': int(len(nn)), 'pairs_below_cbis_p1_threshold': int((nn < thr).sum()), 'exact_zero_distance': int((nn < 1e-6).sum()),
                  'median_nn_full_pool': float(np.median(nn))}
    out['threshold_l2_cbis_train_within_class_nn_p1'] = thr
    out['note'] = 'full-pool NN medians depend on pool size (CC-NET 3000 vs 1104/1106); use matched-n draws for comparison'
    with open(OUT / 'NN_DIVERSITY_PER_DRAW.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
    json.dump(out, open(OUT / 'NN_DIVERSITY_SUMMARY.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    t0 = time.time()
    {'plan': plan, 'fid': run_fid, 'frd': run_frd, 'nn': run_nn}[MODE]()
    print(f'{MODE} done in {time.time() - t0:.0f}s', flush=True)
