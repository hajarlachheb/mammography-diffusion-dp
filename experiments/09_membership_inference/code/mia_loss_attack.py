#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a6ce7f429bd8c26842bd3f5580ba876e161d58373ff200a015a5008076497903
"""Loss-threshold membership inference attack (Yeom et al., 2018) on the saved heads of the main-table models.

Targets: every main-table configuration (both backbones; Real, Mixed, Pretrain at eps 0.1/1/6/60; Real, Mixed, Syn
without DP), seeds 42-44, using each run's selected checkpoint (the model the paper evaluates).
Members: the 1,104 real CBIS-DDSM training patches. Non-members: (a) the 192 validation patches, split at random by
patient from the official training set (same distribution as the members; used for checkpoint selection, never for
training); (b) the 402 official CBIS-DDSM test patches (domain-shift comparison).
Score: minus the per-sample cross-entropy of the true label (no label smoothing), un-flipped input, eval mode.
Metrics (after Grzegorz Skorupko's mia_audit/eval/privacy.py): AUROC, best balanced accuracy, TPR at 1% and 0.1% FPR,
percentile bootstrap 95% CIs over samples (1,000 draws).
Sanity check: each head's CBIS-DDSM test AUROC (malignant positive) is recomputed and compared with the saved value.
Reads checkpoints and features only; writes only into OUT. Never modifies any run.
"""
import csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torchvision import datasets, transforms, models

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
RES = '$MDP_RESULTS'
WS = '$MDP_WORKSPACE'
DATA = '$MDP_DATA'
DINO_FEATS = '$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt'
SEEDS = (42, 43, 44)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False)

# ---------------------------------------------------------------- inventory
inv = []
for s in SEEDS:
    inv += [('swin', 'inf', 'Real', f'{RES}/paper_final/eps1_followup/swin_runs/RealNoDP_epsnone_lr1e-2_seed{s}', s),
            ('swin', 'inf', 'Mixed', f'{RES}/paper_final/eps1_followup/swin_runs/MixedNoDP_epsnone_lr1e-2_seed{s}', s),
            ('swin', 'inf', 'Syn', f'{RES}/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{s}', s),
            ('dino', 'inf', 'Real', f'{WS}/analysis/table1_completion_study_20261114/runs/dino_RealNP_epsnone_lr0.01_seed{s}', s),
            ('dino', 'inf', 'Mixed', f'{WS}/analysis/table1_completion_study_20261114/runs/dino_MixedNP_epsnone_lr0.01_seed{s}', s),
            ('dino', 'inf', 'Syn', f'{WS}/analysis/table1_completion_study_20261114/runs/dino_SynNP_epsnone_lr0.001_seed{s}', s)]
    for bb in ('swin', 'dino'):
        for st, tag in (('Real', 'Real'), ('Mixed', 'Mixed'), ('Pretrain', 'SynPre')):
            inv.append((bb, '0.1', st, f'{RES}/midl_supervisor_additions_20261120/eps01_runs/{bb}_{tag}_eps0.1_lr0.001_seed{s}', s))
ROUTE = {'Real-only': 'Real', 'Augmentation': 'Mixed', 'SynPre+RealFT': 'Pretrain'}
for line in open(Path(__file__).with_name('run_dirs.tsv')):
    d, bb, eps, route, seed = line.rstrip('\n').split('\t')
    var, rest = d.split('/', 1)
    cands = {'$MDP_RESULTS': [RES, WS + '/results'], '$MDP_WS': [WS]}[var]
    real = next(os.path.join(c, rest) for c in cands if os.path.isdir(os.path.join(c, rest)))
    inv.append((bb, eps, ROUTE[route], real, int(seed)))
assert len(inv) == 90, len(inv)
for r in inv:
    assert os.path.isdir(r[3]), r[3]

# ---------------------------------------------------------------- data
def ckpt_path(bb, d):
    return os.path.join(d, 'best_model.pth' if bb == 'swin' else 'best_head.pth')

TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
SETS = {'member': f'{DATA}/clean_richard_stage1_v1/real_train', 'val': f'{DATA}/cbis-ddsm/val', 'test': f'{DATA}/cbis-ddsm/test'}

def make_swin():
    m = models.swin_t(weights=None)
    m.head = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
    return m

def backbone_digest(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        if not k.startswith('head.'):
            h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

swin_feats = {}  # backbone digest -> {set: (X, y, names)}
def swin_features(sd):
    dg = backbone_digest(sd)
    if dg in swin_feats:
        return swin_feats[dg], dg
    m = make_swin(); m.load_state_dict(sd); m.eval().to(dev)
    out = {}
    for name, root in SETS.items():
        ds = datasets.ImageFolder(root, transform=TF)
        assert ds.class_to_idx == {'is_benign_false': 0, 'is_benign_true': 1}
        X = []
        for i in range(0, len(ds), 64):
            xb = torch.stack([ds[j][0] for j in range(i, min(i + 64, len(ds)))]).to(dev)
            f = m.flatten(m.avgpool(m.permute(m.norm(m.features(xb)))))
            X.append(f.float().cpu())
        out[name] = (torch.cat(X), torch.tensor(ds.targets), [os.path.basename(p) for p, _ in ds.samples])
    swin_feats[dg] = out
    print(f'swin features computed for backbone {dg[:12]}: ' + ', '.join(f'{k} {v[0].shape[0]}' for k, v in out.items()), flush=True)
    return out, dg

blob = torch.load(DINO_FEATS, map_location='cpu', weights_only=False)
tr = blob['sets']['train_realsyn']
ridx = [i for i, p in enumerate(tr['relative_paths']) if os.path.basename(p).startswith('real__')]
assert len(ridx) == 1104
dino = {'member': (tr['features'][ridx, 0], tr['targets'][ridx], [os.path.basename(tr['relative_paths'][i]) for i in ridx]),
        'val': (blob['sets']['val']['features'], blob['sets']['val']['targets'], [os.path.basename(p) for p in blob['sets']['val']['relative_paths']]),
        'test': (blob['sets']['cbis_test']['features'], blob['sets']['cbis_test']['targets'], [os.path.basename(p) for p in blob['sets']['cbis_test']['relative_paths']])}
assert dino['member'][0].shape == (1104, 384) and len(dino['val'][1]) == 192 and len(dino['test'][1]) == 402

# ---------------------------------------------------------------- metrics (Grzegorz's privacy.py conventions)
def roc_points(s, y):
    o = np.argsort(-s, kind='mergesort'); s, y = s[o], y[o]
    d = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[d]; fp = (d + 1) - tp
    return fp / max(1, (y == 0).sum()), tp / max(1, y.sum())

def auroc(s, y):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def tpr_at(s, y, fpr):
    f, t = roc_points(s, y); ok = np.nonzero(f <= fpr + 1e-12)[0]
    return float(t[ok].max()) if len(ok) else 0.0

def bal_acc(s, y):
    f, t = roc_points(s, y); return float(np.max((t + 1 - f) / 2))

def metrics(s, y):
    return {'auroc': auroc(s, y), 'balanced_acc': bal_acc(s, y), 'tpr@0.01': tpr_at(s, y, 0.01), 'tpr@0.001': tpr_at(s, y, 0.001)}

def boot(s, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); pt = metrics(s, y); draws = {k: [] for k in pt}
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        if y[i].min() == y[i].max():
            continue
        for k, v in metrics(s[i], y[i]).items():
            draws[k].append(v)
    for k in list(pt):
        pt[k + '_lo'], pt[k + '_hi'] = (float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5)))
    return pt

def test_auroc_saved(bb, d):
    m = json.load(open(os.path.join(d, 'test_metrics.json')))
    if bb == 'swin':
        return m['datasets']['cbis_ddsm']['malignant']['auc_roc']
    return m['test']['cbis_test']['auroc']

# ---------------------------------------------------------------- attack
ce = nn.CrossEntropyLoss(reduction='none')
rows, per_sample, digests = [], [], set()
t0 = time.time()
for bb, eps, st, d, seed in inv:
    ck = torch.load(ckpt_path(bb, d), map_location='cpu', weights_only=False)
    if bb == 'swin':
        sd = ck['model_state_dict']; feats, dg = swin_features(sd); digests.add(dg)
        head = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
        head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('head.')})
    else:
        feats = dino
        head = nn.Sequential(nn.Linear(384, 192), nn.LeakyReLU(0.2), nn.Linear(192, 2))
        head.load_state_dict(ck['head_state_dict'])
    head.eval()
    out = {}
    for name, (X, y, names) in feats.items():
        z = head(X); out[name] = (-ce(z, y).numpy(), torch.softmax(z, 1)[:, 0].numpy(), y.numpy(), names)
    yt = out['test'][2]; mine = auroc(out['test'][1], (yt == 0).astype(int)); saved = test_auroc_saved(bb, d)
    base = {'backbone': bb, 'epsilon': eps, 'strategy': st, 'seed': seed, 'run_dir': d,
            'test_auroc_recomputed': mine, 'test_auroc_saved': saved, 'repro_abs_diff': abs(mine - saved)}
    for nm in ('val', 'test'):
        s = np.r_[out['member'][0], out[nm][0]]; y = np.r_[np.ones(len(out['member'][0]), int), np.zeros(len(out[nm][0]), int)]
        rows.append({**base, 'nonmember_set': nm, 'n_members': int(y.sum()), 'n_nonmembers': int((y == 0).sum()),
                     'mean_loss_member': float(-out['member'][0].mean()), 'mean_loss_nonmember': float(-out[nm][0].mean()),
                     **boot(s, y)})
    for nm, (sc, _, yy, names) in out.items():
        per_sample += [{'backbone': bb, 'epsilon': eps, 'strategy': st, 'seed': seed, 'set': nm, 'file': n, 'label': int(t), 'score': float(v)}
                       for n, t, v in zip(names, yy, sc)]
    print(f'{bb:4s} eps {eps:>3s} {st:8s} seed {seed}  repro |d|={abs(mine - saved):.1e}  '
          f'AUROC val {rows[-2]["auroc"]:.3f} test {rows[-1]["auroc"]:.3f}  ({time.time() - t0:.0f}s)', flush=True)

def wcsv(p, rs):
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
wcsv(OUT / 'MIA_LOSS_PER_RUN.csv', rows)
import gzip
with gzip.open(OUT / 'MIA_LOSS_PER_SAMPLE.csv.gz', 'wt', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_sample[0])); w.writeheader(); w.writerows(per_sample)

# summary: mean and SD over seeds per configuration and non-member set
from collections import defaultdict
g = defaultdict(list)
for r in rows:
    g[(r['backbone'], r['epsilon'], r['strategy'], r['nonmember_set'])].append(r)
summ = []
order = {'inf': 0, '0.1': 1, '1': 2, '6': 3, '60': 4}
for k in sorted(g, key=lambda k: (k[0], order[k[1]], k[2], k[3])):
    rs = g[k]; e = {'backbone': k[0], 'epsilon': k[1], 'strategy': k[2], 'nonmember_set': k[3], 'n_seeds': len(rs)}
    for m in ('auroc', 'balanced_acc', 'tpr@0.01', 'tpr@0.001'):
        v = np.array([r[m] for r in rs]); e[m + '_mean'] = float(v.mean()); e[m + '_sd'] = float(v.std(ddof=1))
    e['max_repro_abs_diff'] = max(r['repro_abs_diff'] for r in rs)
    summ.append(e)
wcsv(OUT / 'MIA_LOSS_SUMMARY.csv', summ)
json.dump({'n_models': len(inv), 'swin_backbone_digests': sorted(digests), 'device': dev, 'torch': torch.__version__,
           'max_repro_abs_diff': max(r['repro_abs_diff'] for r in rows), 'seconds': time.time() - t0},
          open(OUT / 'MIA_LOSS_RUN_INFO.json', 'w'), indent=1)
print('done', json.load(open(OUT / 'MIA_LOSS_RUN_INFO.json')), flush=True)
