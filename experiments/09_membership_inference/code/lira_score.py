#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 17e1eda33fa16359f6972b18228a28a6ee828be05cb6f9dba073a8ac67f8b67c
"""Score online and offline LiRA (Carlini et al., 2022) against the main-table models, plus a shadow-on-shadow check.

Inputs: lira/features_{bb}.pt (pool = 1,104 training + 192 validation patches, variant 0 = un-flipped), the shadow
outputs in lira/shadows, and the target runs listed in loss_attack/MIA_LOSS_PER_RUN.csv (seeds 42-44).
Statistic: phi = z_true - z_other (logit-scaled confidence of the true label).
Online LiRA: log N(phi_t; mu_in(x), s_in) - log N(phi_t; mu_out(x), s_out), with per-sample means over the shadows
that did / did not train on x and one global SD per side (recommended for few shadows).
Offline LiRA: (phi_t - mu_out(x)) / s_out.
Targets: members = 1,104 training patches, non-members = 192 validation patches.
Shadow check: each shadow j in turn is the target, the other 15 are the references; members = its 648 in-patches,
non-members = its 648 out-patches. This measures the attack's power on models of the same recipe where membership
truly varies, with TPR at 0.1% FPR resolvable.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import norm, rankdata

M = Path(sys.argv[1]); L = M / 'lira'
torch.set_grad_enabled(False)

def roc_points(s, y):
    o = np.argsort(-s, kind='mergesort'); s, y = s[o], y[o]
    d = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[d]; fp = (d + 1) - tp
    return fp / max(1, (y == 0).sum()), tp / max(1, y.sum())
def auroc(s, y):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def tpr_at(s, y, fpr):
    f, t = roc_points(s, y); ok = np.nonzero(f <= fpr + 1e-12)[0]
    return float(t[ok].max()) if len(ok) else 0.0
def metrics(s, y):
    f, t = roc_points(s, y)
    return {'auroc': auroc(s, y), 'balanced_acc': float(np.max((t + 1 - f) / 2)),
            'tpr@0.01': tpr_at(s, y, 0.01), 'tpr@0.001': tpr_at(s, y, 0.001)}
def boot(s, y, n=1000, seed=0):
    rng = np.random.default_rng(seed); pt = metrics(s, y); dr = {k: [] for k in pt}
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        if y[i].min() == y[i].max(): continue
        for k, v in metrics(s[i], y[i]).items(): dr[k].append(v)
    for k in list(pt):
        pt[k + '_lo'], pt[k + '_hi'] = float(np.percentile(dr[k], 2.5)), float(np.percentile(dr[k], 97.5))
    return pt

def phi(logits, y):
    z = np.asarray(logits, float); idx = np.arange(len(y))
    return z[idx, y] - z[idx, 1 - y]

def lira_scores(phi_t, PH, IN):
    """PH: shadows x samples phi; IN: shadows x samples bool."""
    cnt_in, cnt_out = IN.sum(0), (~IN).sum(0)
    mu_in = np.where(cnt_in > 0, (PH * IN).sum(0) / np.maximum(cnt_in, 1), np.nan)
    mu_out = np.where(cnt_out > 0, (PH * ~IN).sum(0) / np.maximum(cnt_out, 1), np.nan)
    s_in = np.nanstd((PH - mu_in)[IN]); s_out = np.nanstd((PH - mu_out)[~IN])
    mu_in = np.where(np.isnan(mu_in), mu_out + np.nanmean(mu_in - mu_out), mu_in)
    online = norm.logpdf(phi_t, mu_in, s_in) - norm.logpdf(phi_t, mu_out, s_out)
    offline = (phi_t - mu_out) / s_out
    return online, offline, {'sd_in': float(s_in), 'sd_out': float(s_out), 'min_in': int(cnt_in.min()), 'min_out': int(cnt_out.min())}

feats = {bb: torch.load(L / f'features_{bb}.pt', map_location='cpu', weights_only=False) for bb in ('swin', 'dino')}
targets = defaultdict(list)
for r in csv.DictReader(open(M / 'loss_attack/MIA_LOSS_PER_RUN.csv')):
    if r['nonmember_set'] == 'val' and r['strategy'] != 'Syn':
        targets[(r['backbone'], r['epsilon'], r['strategy'])].append((int(r['seed']), r['run_dir']))
if (L / 'targets_extra.tsv').exists():   # seeds 45-51 of the main table (written by extra_targets.py)
    for line in open(L / 'targets_extra.tsv'):
        bb, eps, st, seed, d, _ = line.rstrip('\n').split('\t')
        targets[(bb, eps, st)].append((int(seed), d))

def target_logits(bb, d):
    X = feats[bb]['pool_X'][:, 0]
    if bb == 'swin':
        sd = torch.load(f'{d}/best_model.pth', map_location='cpu', weights_only=False)['model_state_dict']
        sd = {k[5:]: v for k, v in sd.items() if k.startswith('head.')}; D = 768
    else:
        sd = torch.load(f'{d}/best_head.pth', map_location='cpu', weights_only=False)['head_state_dict']; D = 384
    h = nn.Sequential(nn.Linear(D, D // 2), nn.LeakyReLU(0.2), nn.Linear(D // 2, 2)); h.load_state_dict(sd); h.eval()
    return h(X).numpy()

per_run, shadow_rows, info = [], [], {}
for key in sorted(targets):
    bb, eps, st = key
    files = sorted((L / 'shadows').glob(f'{bb}_eps{eps}_{st}_k*.npz'))
    if len(files) < 16:
        print('incomplete', key, len(files), flush=True); continue
    S = [np.load(f) for f in files]
    y = S[0]['labels'].astype(int); member = feats[bb]['pool_member'].numpy()
    assert all((s['labels'] == y).all() for s in S)
    PH = np.stack([phi(s['logits'], y) for s in S]); IN = np.stack([s['in_mask'] for s in S])
    info['/'.join(key)] = {'n_shadows': len(S), 'shadow_selected_epochs': [int(s['selected_epoch']) for s in S],
                           'shadow_out_ap_mean': float(np.mean([float(s['out_ap']) for s in S]))}
    for seed, d in sorted(targets[key]):
        pt = phi(target_logits(bb, d), y)
        on, off, st_ = lira_scores(pt, PH, IN)
        lab = member.astype(int)
        for name, sc in (('online', on), ('offline', off)):
            per_run.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'seed': seed, 'attack': f'lira_{name}',
                            'n_members': int(lab.sum()), 'n_nonmembers': int((lab == 0).sum()), **st_, **boot(sc, lab)})
        print(f'{bb} eps {eps:>3s} {st:8s} seed {seed}: online AUROC {per_run[-2]["auroc"]:.3f} offline {per_run[-1]["auroc"]:.3f}', flush=True)
    for j in range(len(S)):
        rest = [i for i in range(len(S)) if i != j]
        on, off, _ = lira_scores(PH[j], PH[rest], IN[rest]); lab = IN[j].astype(int)
        for name, sc in (('online', on), ('offline', off)):
            ok = np.isfinite(sc)  # a patch in (or out of) all 15 reference shadows has no out (in) mean
            shadow_rows.append({'backbone': bb, 'epsilon': eps, 'strategy': st, 'shadow': j, 'attack': f'lira_{name}',
                                'n_dropped': int((~ok).sum()), **metrics(sc[ok], lab[ok])})

def wcsv(p, rs):
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rs for k in r)), restval=''); w.writeheader(); w.writerows(rs)
wcsv(L / 'LIRA_PER_RUN.csv', per_run); wcsv(L / 'LIRA_SHADOW_CHECK_PER_SHADOW.csv', shadow_rows)
summ = []
order = {'inf': 0, '0.1': 1, '1': 2, '6': 3, '60': 4}
for rows, tag in ((per_run, 'target'), (shadow_rows, 'shadow')):
    g = defaultdict(list)
    for r in rows: g[(r['backbone'], r['epsilon'], r['strategy'], r['attack'])].append(r)
    for k in sorted(g, key=lambda k: (k[0], order[k[1]], k[2], k[3])):
        e = {'evaluated_on': tag, 'backbone': k[0], 'epsilon': k[1], 'strategy': k[2], 'attack': k[3], 'n': len(g[k])}
        if tag == 'shadow': e['max_dropped'] = max(r['n_dropped'] for r in g[k])
        for m in ('auroc', 'balanced_acc', 'tpr@0.01', 'tpr@0.001'):
            v = np.array([r[m] for r in g[k]]); e[m + '_mean'] = float(v.mean()); e[m + '_sd'] = float(v.std(ddof=1))
        summ.append(e)
wcsv(L / 'LIRA_SUMMARY.csv', summ)
json.dump(info, open(L / 'LIRA_INFO.json', 'w'), indent=1)
print('done', len(per_run), 'target rows', len(shadow_rows), 'shadow rows', flush=True)
