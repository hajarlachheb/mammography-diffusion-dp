#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 9114f116122603cb7cefe4d08293823d0d30a5a22aa89843fa6c4237900865d4
"""delta ablation analysis (CPU, read-only). Usage: analyze_delta.py <export_dir>
eps 6 fixed, lr 1e-3, arms Real / Mixed / Real matched schedule, seeds 42-44, delta in {1e-4 (Task-1 runs, reused), 1e-5, 1e-6, 1e-7}.
sigma recalibrated per delta by make_private_with_epsilon; everything else as accepted.
Checkpoint: accepted rule (max val benign AUPRC with eps in [4.5, 6.3]). No lr / checkpoint choice uses test data.
Uncertainty: SEED_T95 (df 2), TEST_BOOT95_IMAGE (BCDR), TEST_BOOT95_PATIENT; B = 1000, seed 20261109.
Also: post-hoc re-accounting of the accepted delta-1e-4 models at smaller delta (same mechanism, no retraining).
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts')
from rc_stats import load_swin_preds
from rc_stats_fast import metrics, paired_bootstrap_all, MET
from opacus.accountants.utils import get_noise_multiplier
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

PF = Path('$MDP_RESULTS/paper_final'); DR = PF / 'delta_ablation/swin_runs'
DSN = (('cbis_ddsm', 'CBIS-DDSM'), ('bcdr', 'BCDR'))
NAME = {'Real': 'Real', 'Mixed': 'Mixed', 'RealMatched': 'Real, matched schedule'}
SCHED = {'Real': (1104, 1 / 9, 9, 122), 'RealMatched': (1104, 1 / 33, 33, 33), 'Mixed': (4104, 1 / 33, 33, 124)}
DELTAS = (1e-4, 1e-5, 1e-6, 1e-7); DT = {1e-4: '1e-4', 1e-5: '1e-5', 1e-6: '1e-6', 1e-7: '1e-7'}; SEEDS = (42, 43, 44)
ORDERS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [128, 256, 512]


def rdp_eps(q, s, steps, d):
    return float(get_privacy_spent(orders=ORDERS, rdp=compute_rdp(q=q, noise_multiplier=s, steps=steps, orders=ORDERS), delta=d)[0])


def run_dir(arm, d, s):
    if d == 1e-4:
        return PF / f'task1_lr_check/runs/{arm}_lr1e-3_eps6_seed{s}', 'Task 1 run (delta 1e-4; reproduced bit-identically by gate GD for Real s42)'
    return DR / f'{arm}_eps6_delta{DT[d]}_lr1e-3_seed{s}', 'delta-ablation run'


def stored(f):
    j = json.load(open(f))
    return {ds: {'auroc': j['datasets'][ds]['malignant']['auc_roc'], 'auprc_mal': j['datasets'][ds]['malignant']['auc_prc'],
                 'auprc_ben': j['datasets'][ds]['benign']['auc_prc'], 'n': j['datasets'][ds]['malignant']['test_samples']} for ds, _ in DSN}


ROWS, CFG, P = {}, [], {}
EXP_SIGMA = {}
for arm, (N, q, spe, div) in SCHED.items():
    for d in DELTAS:
        EXP_SIGMA[(arm, d)] = get_noise_multiplier(target_epsilon=6.0, target_delta=d, sample_rate=1 / spe, epochs=300, accountant='rdp')

for arm in SCHED:
    for d in DELTAS:
        for s in SEEDS:
            bd, prov = run_dir(arm, d, s)
            tm = json.load(open(bd / 'test_metrics.json')); tr = json.load(open(bd / 'training_results.json'))
            ep = tm['epoch']; e = tr['epsilon']; dps = tr['rc_dp_setup']; a = tr['rc_args']
            sb = stored(bd / 'test_metrics.json'); sf = stored(bd / 'test_metrics_final.json')
            pb = {ds: load_swin_preds(bd, ds) for ds, _ in DSN}; pf = {ds: load_swin_preds(bd / 'final_epoch', ds) for ds, _ in DSN}
            P[(arm, d, s, 'best')] = pb; P[(arm, d, s, 'final')] = pf
            row = {'backbone': 'swin_t', 'eps_target': 6, 'delta': DT[d], 'lr': '1e-3', 'arm': NAME[arm], 'seed': s, 'sigma': dps['noise_multiplier'],
                   'selected_epoch_1based': ep + 1, 'val_auprc_benign_selected': round(tr['val_auprc'][ep], 6),
                   'eps_at_selected_checkpoint': round(e[ep], 4), 'eps_full_run': round(e[-1], 4)}
            worst = 0.0
            for ds, _ in DSN:
                for m in MET:
                    row[f'{ds}_{m}'] = round(sb[ds][m], 6); row[f'{ds}_{m}_final_epoch'] = round(sf[ds][m], 6)
                for pp, src in ((pb, sb), (pf, sf)):
                    ks = sorted(pp[ds]); mm = metrics([pp[ds][x][0] for x in ks], [pp[ds][x][1] for x in ks])
                    worst = max(worst, abs(mm['auroc'] - src[ds]['auroc']), abs(mm['auprc_mal'] - src[ds]['auprc_mal']))
            row['VERIFY_auroc_auprcmal_max_abs_diff'] = f'{worst:.1e}'; row['source'] = prov
            ROWS[(arm, d, s)] = row
            tl = (bd / 'train.log').read_text(errors='ignore')
            N, q, spe, div = SCHED[arm]; e_re = rdp_eps(q, dps['noise_multiplier'], spe * 300, d)
            m_lr = re.findall(r'Learning rates: backbone=([\d.e-]+), head=([\d.e-]+)', tl); m_tp = re.findall(r'Trainable parameters: ([\d,]+)', tl)
            chk = {'delta_arg': a['delta'] == d, 'delta_in_training_log': f'δ={d}' in tl, 'eps_target_6': a['epsilon'] == 6.0,
                   'sigma_equals_opacus_calibration_for_this_delta': abs(dps['noise_multiplier'] - EXP_SIGMA[(arm, d)]) < 1e-12,
                   'N_train': dps['n_train'] == N, 'sample_rate_q': abs(dps['sample_rate'] - q) < 1e-12, 'steps_per_epoch': dps['steps_per_epoch'] == spe,
                   'clip_C_1.0': dps['max_grad_norm'] == 1.0, 'divisor': dps['expected_batch_size_used'] == div, 'epochs_300': len(e) == 300,
                   'eps_full_le_6': e[-1] <= 6.0 + 1e-9, 'eps_selected_in_[4.5,6.3]': 4.5 <= e[ep] <= 6.3,
                   'eps_recomputed_rdp_at_this_delta_equals_logged': abs(e_re - e[-1]) < 1e-6 * 6,
                   'lr_override_1e-3_in_log': '[rc] lr_override: 1e-05 -> 0.001' in tl,
                   'lr_in_log_1e-3': bool(m_lr) and float(m_lr[-1][1]) == 1e-3, 'trainable_params_296066': bool(m_tp) and m_tp[-1] == '296,066',
                   'test_n_402_1106': sb['cbis_ddsm']['n'] == 402 and sb['bcdr']['n'] == 1106,
                   'auroc_and_malignant_auprc_reproduce_from_predictions': worst < 1e-4}
            CFG.append({'arm': NAME[arm], 'delta': DT[d], 'seed': s, 'run': bd.name, 'sigma': dps['noise_multiplier'], 'sigma_expected': EXP_SIGMA[(arm, d)],
                        'eps_full_logged': e[-1], 'eps_full_recomputed_rdp': e_re, 'eps_selected': e[ep],
                        **{f'CHECK_{k}': v for k, v in chk.items()}, 'ACCEPTED': all(chk.values())})


def contrast(label, xa, xd, ya, yd, ck, out):
    ka = [(xa, xd, s, ck) for s in SEEDS]; kb = [(ya, yd, s, ck) for s in SEEDS]; tc = st.t.ppf(0.975, 2)
    for ds, dn in DSN:
        keys = sorted(P[ka[0]][ds]); a1 = [P[k][ds] for k in ka]; a2 = [P[k][ds] for k in kb]
        bp = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=True)
        bi = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=False) if ds == 'bcdr' else None
        sfx = '' if ck == 'best' else '_final_epoch'
        for m in MET:
            d = np.array([ROWS[(xa, xd, s)][f'{ds}_{m}{sfx}'] - ROWS[(ya, yd, s)][f'{ds}_{m}{sfx}'] for s in SEEDS]); mu, sd = d.mean(), d.std(ddof=1)
            out.append({'comparison': label, 'contrast': f'{NAME[xa]} (delta {DT[xd]}) - {NAME[ya]} (delta {DT[yd]})', 'checkpoint': ck,
                        'dataset': dn, 'metric': m, 'per_seed_42_43_44': ' / '.join(f'{v:+.4f}' for v in d), 'mean': round(mu, 4),
                        'sd_ddof1': round(sd, 4), 'n_seeds_positive': f'{int((d > 0).sum())}/3',
                        'SEED_T95': f'[{mu - tc * sd / np.sqrt(3):+.4f}, {mu + tc * sd / np.sqrt(3):+.4f}]',
                        'TEST_BOOT95_IMAGE': f'[{bi[m][1]:+.4f}, {bi[m][2]:+.4f}]' if bi else 'n/a (CBIS: patient bootstrap only)',
                        'TEST_BOOT95_PATIENT': f'[{bp[m][1]:+.4f}, {bp[m][2]:+.4f}]' + (' (reconstructed patients)' if ds == 'bcdr' else ' (patient IDs)')})


con = []
for d in DELTAS:
    for ck in ('best', 'final'):
        for x, y in (('Mixed', 'Real'), ('Mixed', 'RealMatched'), ('RealMatched', 'Real')):
            contrast(f'WITHIN_DELTA_{DT[d]}', x, d, y, d, ck, con)
for arm in SCHED:
    for d in DELTAS[1:]:
        for ck in ('best', 'final'):
            contrast(f'DELTA_EFFECT_{NAME[arm]}', arm, d, arm, 1e-4, ck, con)
# trend: per-seed slope of AUROC vs log10(delta)
trend = []
for arm in SCHED:
    for ds, dn in DSN:
        sl = [np.polyfit(np.log10(DELTAS), [ROWS[(arm, d, s)][f'{ds}_auroc'] for d in DELTAS], 1)[0] for s in SEEDS]
        g = [np.polyfit(np.log10(DELTAS), [ROWS[('Mixed', d, s)][f'{ds}_auroc'] - ROWS[(arm, d, s)][f'{ds}_auroc'] for d in DELTAS], 1)[0] for s in SEEDS] if arm != 'Mixed' else None
        mu, sd = np.mean(sl), np.std(sl, ddof=1); tc = st.t.ppf(0.975, 2)
        r = {'arm': NAME[arm], 'dataset': dn, 'auroc_slope_per_decade_of_delta_seedmean': round(mu, 4),
             'SEED_T95': f'[{mu - tc * sd / np.sqrt(3):+.4f}, {mu + tc * sd / np.sqrt(3):+.4f}]', 'per_seed': ' / '.join(f'{v:+.4f}' for v in sl)}
        if g:
            mg, sg = np.mean(g), np.std(g, ddof=1)
            r.update({f'mixed_minus_arm_gap_slope_per_decade': round(mg, 4), 'gap_slope_SEED_T95': f'[{mg - tc * sg / np.sqrt(3):+.4f}, {mg + tc * sg / np.sqrt(3):+.4f}]'})
        trend.append(r)
# post-hoc re-accounting of the accepted (delta 1e-4) schedules
reacc = []
SIG = {('Real', 1): 20.3125, ('Real', 6): 4.3359375, ('Real', 60): 0.9613037109375, ('Mixed', 1): 10.625, ('Mixed', 6): 2.34375,
       ('Mixed', 60): 0.6830978393554688, ('Real, matched schedule', 6): 2.34375, ('Real, matched schedule', 1): 10.625}
SP = {'Real': (1 / 9, 2700), 'Mixed': (1 / 33, 9900), 'Real, matched schedule': (1 / 33, 9900)}
for (arm, e), sg in SIG.items():
    q, steps = SP[arm]
    reacc.append({'arm': arm, 'eps_target_at_delta_1e-4': e, 'sigma': sg, 'q': q, 'steps': steps,
                  **{f'eps_at_delta_{DT[d]}': round(rdp_eps(q, sg, steps, d), 3) for d in DELTAS},
                  'note': 'same trained mechanism, re-accounted (RDP); no retraining'})
sig_tab = [{'arm': NAME[a], 'delta': DT[d], 'sigma_opacus_calibrated': round(EXP_SIGMA[(a, d)], 6)} for a in SCHED for d in DELTAS]

ex = Path(sys.argv[1]); ex.mkdir(parents=True, exist_ok=True)


def dump(rr, name):
    f = []
    for r in rr:
        f += [k for k in r if k not in f]
    with open(ex / name, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=f); w.writeheader(); w.writerows(rr)


dump(list(ROWS.values()), 'DELTA_PER_RUN.csv'); dump(CFG, 'DELTA_CONFIG_VALIDATION.csv'); dump(con, 'DELTA_CONTRASTS.csv')
dump(trend, 'DELTA_TREND.csv'); dump(reacc, 'DELTA_REACCOUNTING_EXISTING_MODELS.csv'); dump(sig_tab, 'DELTA_SIGMA_BY_DELTA.csv')
print('runs', len(ROWS), 'accepted', sum(c['ACCEPTED'] for c in CFG), '/', len(CFG))
for c in CFG:
    if not c['ACCEPTED']:
        print('NOT ACCEPTED', c['run'], [k for k, v in c.items() if k.startswith('CHECK_') and v is False])
for t in sig_tab:
    print(t)
for arm in SCHED:
    for d in DELTAS:
        rr = [ROWS[(arm, d, s)] for s in SEEDS]
        print(f"{NAME[arm]:24s} d{DT[d]} sigma {rr[0]['sigma']:.4f} val {np.mean([r['val_auprc_benign_selected'] for r in rr]):.3f} "
              f"test {np.mean([r['cbis_ddsm_auroc'] for r in rr]):.3f} / {np.mean([r['bcdr_auroc'] for r in rr]):.3f}  final {np.mean([r['cbis_ddsm_auroc_final_epoch'] for r in rr]):.3f} / {np.mean([r['bcdr_auroc_final_epoch'] for r in rr]):.3f}")
for c in con:
    if c['metric'] == 'auroc':
        print(f"{c['comparison'][:30]:30s} {c['checkpoint']:5s} {c['contrast'][:62]:62s} {c['dataset']:9s} {c['mean']:+.4f} {c['n_seeds_positive']} t{c['SEED_T95']} img{c['TEST_BOOT95_IMAGE'][:18]} pat{c['TEST_BOOT95_PATIENT'][:18]}")
for t in trend:
    print(t)
for r in reacc:
    print(r)
