#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a93cc532c3fd65e274b39ccfd6480ea04c168dfde96f8c9041706e3ae9304411
"""Per-seed metrics, summaries and seed-paired comparisons for all A/M1/C + reviewer-control arms.
Reads accepted evaluator prediction CSVs (private) and writes AGGREGATE tables only.
Test-sampling uncertainty: paired bootstrap over test images, B=1000, seed 20261109
  CBIS: patient-cluster bootstrap (CBIS P_xxxxx ids are reliable)   BCDR: image-level (primary) + reconstructed-patient (secondary)
Training-seed uncertainty: sample SD (ddof=1) of per-seed deltas and t-interval mean +/- t_{0.975,2} SD/sqrt(3) (n=3; very wide; descriptive).
Missing arms/seeds are reported as missing, never filled."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, str(Path(__file__).parent))
from rc_stats import load_swin_preds
from rc_stats_fast import metrics, paired_bootstrap_all  # 2026-11-10: exact-equivalent fast path, see verify_fast_stats.py

RC = Path('$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109')
R = Path('$MDP_LEGACY_RESULTS'); N = Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs')
ARMS = {  # name: (dir pattern, DP?, description)
 'A': (R / 'CLEAN_RICHARD_STAGE1_v1/CLEAN_RICHARD_S1_real_swin_refmlp_head_dp_eps6_seed{}', 'DP eps6', 'Real-only, bs128, q 1/9 (accepted)'),
 'M1': (R / 'CLEAN_RICHARD_M1_v1/CLEAN_RICHARD_M1_real_bs34_swin_refmlp_head_dp_eps6_seed{}', 'DP eps6', 'Real-only, bs34, q 1/33 (accepted)'),
 'C': (R / 'CLEAN_RICHARD_STAGE1_v1/CLEAN_RICHARD_S1_realsyn_swin_refmlp_head_dp_eps6_seed{}', 'DP eps6', 'Real + CC-NET, bs128, q 1/33 (accepted)'),
 'CPERM': (N / 'CPERM_eps6_seed{}', 'DP eps6', 'Real + CC-NET with permuted synthetic labels'),
 'SYNONLY_NP': (N / 'SYNONLY_NP_seed{}', 'non-DP', 'CC-NET only, non-private head'),
 'SYNONLY_DP': (N / 'SYNONLY_DP_eps6_seed{}', 'DP eps6 (classifier only)', 'CC-NET only, DP head, sigma recalibrated'),
 'SYNPRE_DPFT': (N / 'SYNPRE_DPFT_eps6_seed{}', 'DP eps6 (fine-tune stage only)', 'non-DP CC-NET head pretraining -> Real-only DP fine-tune (A schedule)'),
 'A_INF': (N / 'A_INF_seed{}', 'non-DP', 'Real-only, bs128, 300 ep (2,700 updates)'),
 'M1_INF': (N / 'M1_INF_bs34_seed{}', 'non-DP', 'Real-only, bs34, 300 ep (9,900 updates)'),
 'C_INF': (N / 'C_INF_seed{}', 'non-DP', 'Real + CC-NET, bs128, 300 ep (9,900 updates)'),
 'M1_LR3e-6': (N / 'M1_LR0.000003_bs34_seed{}', 'DP eps6', 'M1 with lr 3e-6'),
 'M1_LR3e-5': (N / 'M1_LR0.00003_bs34_seed{}', 'DP eps6', 'M1 with lr 3e-5'),
 'M1_DIV124': (N / 'M1_DIV124_bs34_seed{}', 'DP eps6', 'M1 with averaging divisor 124 (post-processing)'),
}
PRIMARY = [('C', 'CPERM'), ('C', 'M1'), ('SYNPRE_DPFT', 'A'), ('M1_DIV124', 'M1')]
EXPLORATORY = [('C', 'A'), ('M1', 'A'), ('CPERM', 'M1'), ('CPERM', 'A'), ('SYNPRE_DPFT', 'M1'), ('SYNPRE_DPFT', 'C'),
               ('SYNONLY_NP', 'A'), ('SYNONLY_NP', 'M1'), ('SYNONLY_NP', 'C'), ('SYNONLY_DP', 'A'), ('SYNONLY_DP', 'SYNONLY_NP'),
               ('C_INF', 'A_INF'), ('C_INF', 'M1_INF'), ('M1_INF', 'A_INF'), ('A_INF', 'A'), ('C_INF', 'C'),
               ('M1_LR3e-6', 'M1'), ('M1_LR3e-5', 'M1')]
# POST HOC (added 2026-11-10 after seeing results; labelled 'posthoc' in output)
POSTHOC = [('SYNPRE_DPFT', 'SYNONLY_NP'), ('SYNONLY_NP', 'A_INF'), ('SYNONLY_NP', 'C_INF')]
SEEDS = (42, 43, 44)
DS = {'cbis_ddsm': 'CBIS-DDSM', 'bcdr': 'BCDR'}
MET = ('auroc', 'auprc_mal', 'auprc_ben')

def load(arm):
    out = {}
    for s in SEEDS:
        d = Path(str(ARMS[arm][0]).format(s))
        if (d / 'test_metrics.json').exists():
            out[s] = {ds: load_swin_preds(d, ds) for ds in DS}
            tm = json.load(open(d / 'test_metrics.json'))
            out[s]['_sel'] = tm.get('epoch')
            tr = json.load(open(d / 'training_results.json'))
            out[s]['_eps_full'] = tr['epsilon'][-1] if tr.get('epsilon') else None
            out[s]['_eps_sel'] = tr['epsilon'][tm['epoch']] if tr.get('epsilon') else None
    return out

P = {a: load(a) for a in ARMS}
per, summ, missing = [], [], []
for a in ARMS:
    if len(P[a]) < 3:
        missing.append({'arm': a, 'seeds_present': sorted(P[a])})
    for s in SEEDS:
        if s not in P[a]: continue
        for ds, dn in DS.items():
            d = P[a][s][ds]; ks = sorted(d)
            m = metrics([d[k][0] for k in ks], [d[k][1] for k in ks])
            per.append({'arm': a, 'privacy': ARMS[a][1], 'description': ARMS[a][2], 'seed': s, 'dataset': dn, 'n_test': len(ks),
                        'selected_epoch_1based': P[a][s]['_sel'] + 1, 'eps_selected': '' if P[a][s]['_eps_sel'] is None else round(P[a][s]['_eps_sel'], 4),
                        'eps_full_run': '' if P[a][s]['_eps_full'] is None else round(P[a][s]['_eps_full'], 4), **{k: round(v, 4) for k, v in m.items()}})
for a in ARMS:
    for dn in DS.values():
        rr = [r for r in per if r['arm'] == a and r['dataset'] == dn]
        if not rr: continue
        row = {'arm': a, 'privacy': ARMS[a][1], 'description': ARMS[a][2], 'dataset': dn, 'n_seeds': len(rr)}
        for m in MET:
            v = np.array([r[m] for r in rr]); row[f'{m}_mean'] = round(v.mean(), 4); row[f'{m}_sd_ddof1'] = round(v.std(ddof=1), 4) if len(v) > 1 else ''
        summ.append(row)
pairs = []
tcrit = st.t.ppf(0.975, 2)
for kind, comps in (('primary', PRIMARY), ('exploratory', EXPLORATORY), ('posthoc', POSTHOC)):
    for a1, a2 in comps:
        if len(P[a1]) < 3 or len(P[a2]) < 3:
            pairs.append({'type': kind, 'comparison': f'{a1} - {a2}', 'status': 'MISSING ARM/SEEDS'}); continue
        for ds, dn in DS.items():
            keys = sorted(P[a1][42][ds])
            A1 = [P[a1][s][ds] for s in SEEDS]; A2 = [P[a2][s][ds] for s in SEEDS]
            cl = ds == 'cbis_ddsm'
            boot = paired_bootstrap_all(keys, A1, A2, B=1000, cluster=cl)
            boot2 = None if cl else paired_bootstrap_all(keys, A1, A2, B=1000, cluster=True)
            for m in MET:
                per_s = []
                for s in SEEDS:
                    d1, d2 = P[a1][s][ds], P[a2][s][ds]
                    per_s.append(metrics([d1[k][0] for k in keys], [d1[k][1] for k in keys])[m] - metrics([d2[k][0] for k in keys], [d2[k][1] for k in keys])[m])
                per_s = np.array(per_s); mu, sd = per_s.mean(), per_s.std(ddof=1)
                _, lo, hi, _ = boot[m]
                row = {'type': kind, 'comparison': f'{a1} - {a2}', 'status': 'ok', 'dataset': dn, 'metric': m,
                       'delta_s42': round(per_s[0], 4), 'delta_s43': round(per_s[1], 4), 'delta_s44': round(per_s[2], 4),
                       'delta_mean': round(mu, 4), 'delta_sd_seed_ddof1': round(sd, 4), 'n_seeds_positive': f'{int((per_s > 0).sum())}/3',
                       'seed_t95_lo': round(mu - tcrit * sd / np.sqrt(3), 4), 'seed_t95_hi': round(mu + tcrit * sd / np.sqrt(3), 4),
                       'test_boot95_lo': round(lo, 4), 'test_boot95_hi': round(hi, 4),
                       'test_boot_unit': 'patient-cluster' if cl else 'image'}
                if not cl:
                    _, lo2, hi2, _ = boot2[m]
                    row.update({'bcdr_recon_patient_boot95_lo': round(lo2, 4), 'bcdr_recon_patient_boot95_hi': round(hi2, 4)})
                pairs.append(row); print(row['comparison'], dn, m, row['delta_mean'], flush=True)
def dump(rows, name):
    if not rows: return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(RC / 'tables' / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
dump(per, 'RESULTS_PER_SEED.csv'); dump(summ, 'RESULTS_SUMMARY.csv'); dump(pairs, 'PAIRED_COMPARISONS.csv')
(RC / 'tables' / 'MISSING_ARMS.json').write_text(json.dumps(missing, indent=1))
print('missing', missing)
