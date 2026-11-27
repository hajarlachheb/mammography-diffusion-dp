"""Shared metric / bootstrap helpers for the reviewer-control analyses (no I/O of private data beyond reading)."""
import csv, re
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def metrics(y_mal, p_mal):
    y = np.asarray(y_mal).astype(int); p = np.asarray(p_mal, float)
    return {'auroc': roc_auc_score(y, p), 'auprc_mal': average_precision_score(y, p),
            'auprc_ben': average_precision_score(1 - y, 1 - p)}

def load_swin_preds(run_dir, dataset):
    """accepted evaluator CSV -> dict relpath -> (y_mal, p_mal)"""
    f = Path(run_dir) / f'predictions_{dataset}_test_metrics.csv'
    out = {}
    for r in csv.DictReader(open(f)):
        rel = r['class_name'] + '/' + r['filename']
        out[rel] = (int(r['malignant_label']), float(r['malignant_probability']))
    return out

def load_dino_preds(run_dir, dataset):
    key = {'bcdr': 'bcdr_test', 'cbis_ddsm': 'cbis_test'}[dataset]
    out = {}
    for r in csv.DictReader(open(Path(run_dir) / 'test_predictions.csv')):
        if r['dataset'] == key:
            out[r['relative_path']] = (int(r['gt_malignant']), float(r['p_malignant']))
    return out

def patient_of(rel):
    m = re.search(r'patient(?:bcdr|cbis-ddsm)__([A-Za-z0-9_]+?)_image', rel)
    return m.group(1) if m else rel

def paired_bootstrap(keys, arm_preds_a, arm_preds_b, metric, B=2000, seed=20261109, cluster=False):
    """arm_preds_x: list over seeds of dict rel->(y,p). Returns point delta (mean over seeds of a_s - b_s),
    percentile 95% CI over test resamples (image-level or reconstructed-patient cluster)."""
    keys = list(keys)
    y = np.array([arm_preds_a[0][k][0] for k in keys])
    PA = np.array([[d[k][1] for k in keys] for d in arm_preds_a]); PB = np.array([[d[k][1] for k in keys] for d in arm_preds_b])
    def stat(idx):
        return np.mean([metrics(y[idx], PA[s][idx])[metric] - metrics(y[idx], PB[s][idx])[metric] for s in range(len(PA))])
    full = np.arange(len(keys)); point = stat(full)
    rng = np.random.default_rng(seed); bs = []
    if cluster:
        pats = np.array([patient_of(k) for k in keys]); up = np.unique(pats)
        groups = {p: np.where(pats == p)[0] for p in up}
    for _ in range(B):
        if cluster:
            idx = np.concatenate([groups[p] for p in rng.choice(up, len(up), replace=True)])
        else:
            idx = rng.integers(0, len(keys), len(keys))
        if y[idx].min() == y[idx].max():
            continue
        bs.append(stat(idx))
    bs = np.asarray(bs)
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(bs)
