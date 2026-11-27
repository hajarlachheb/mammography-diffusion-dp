"""Fast drop-in equivalents of rc_stats.metrics / paired_bootstrap (2026-11-10).
Same definitions as sklearn roc_auc_score / average_precision_score (verified in verify_fast_stats.py) and the SAME
bootstrap index stream as rc_stats.paired_bootstrap (rng = default_rng(20261109), identical draw order, identical
skip rule for single-class resamples). All three metrics are computed from one stream, which is what three separate
rc_stats.paired_bootstrap calls with the same seed would produce."""
import numpy as np
from scipy.stats import rankdata
from rc_stats import patient_of

MET = ('auroc', 'auprc_mal', 'auprc_ben')


def auroc(y, p):
    y = np.asarray(y, bool); r = rankdata(p)  # average ranks for ties == sklearn (Mann-Whitney)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, s):
    """sklearn average_precision_score: sum_k (R_k - R_{k-1}) P_k over distinct thresholds, descending."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    o = np.argsort(-s, kind='mergesort'); y = y[o]; s = s[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]  # last index of each distinct-score block
    tp = np.cumsum(y)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def metrics(y_mal, p_mal):
    y = np.asarray(y_mal).astype(int); p = np.asarray(p_mal, float)
    return {'auroc': auroc(y, p), 'auprc_mal': ap(y, p), 'auprc_ben': ap(1 - y, 1 - p)}


def paired_bootstrap_all(keys, arm_preds_a, arm_preds_b, B=1000, seed=20261109, cluster=False):
    """Returns {metric: (point, lo, hi, n_valid)} for all three metrics from one index stream."""
    keys = list(keys)
    y = np.array([arm_preds_a[0][k][0] for k in keys])
    PA = np.array([[d[k][1] for k in keys] for d in arm_preds_a]); PB = np.array([[d[k][1] for k in keys] for d in arm_preds_b])

    def stat(idx):
        out = np.zeros(3)
        for s in range(len(PA)):
            ma, mb = metrics(y[idx], PA[s][idx]), metrics(y[idx], PB[s][idx])
            out += [ma[m] - mb[m] for m in MET]
        return out / len(PA)
    point = stat(np.arange(len(keys)))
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
    return {m: (float(point[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5)), len(bs))
            for i, m in enumerate(MET)}
