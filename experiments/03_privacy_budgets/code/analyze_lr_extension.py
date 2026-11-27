#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: b244f8297fd2411f9bb2896ec5427a381ed201bb817c73d2a39b97fba6e1fd1b
"""lr-tuning extension: analysis + export (CPU, read-only on runs). Usage: analyze_lr_extension.py <block> <export_dir>
  block = P1  : DINOv3 eps 6, arms Real / Real matched / Mixed / Mixed shuffled, lr {1e-5 (accepted), 1e-4, 1e-3, 1e-2}.
(The Swin-T blocks are added to this script when their runs exist.)

Rules applied:
  * best lr per arm = highest seed-mean VALIDATION benign AUPRC at the selected checkpoint (candidates: every lr run);
    test metrics are never used for lr or checkpoint choice. Ties -> lower lr (not expected with float metrics).
  * selected checkpoint = the accepted rule (max val benign AUPRC with eps in [0.75, 1.05] x target).
  * every contrast is reported twice, labelled: (i) OWN_BEST_LR: each arm at its own validation-best lr;
    (ii) COMMON_LR_1e-3 and COMMON_LR_1e-2: all arms at the same lr.
  * uncertainty, separately labelled: SEED_T95 (training seeds, df = n-1), TEST_BOOT95_IMAGE (BCDR only, paired image
    bootstrap), TEST_BOOT95_PATIENT (CBIS patient IDs / BCDR reconstructed patients); B = 1000, seed 20261109.
  * metrics reported = the trainer's own stored values (test_metrics.json / final_test_metrics.json); they are re-verified
    from the per-image predictions (VERIFY columns). Per-image predictions are NOT exported.
"""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts')
from rc_stats_fast import metrics, paired_bootstrap_all, MET

X = Path('$MDP_RESULTS/paper_final/lr_tuning_extension')
PF = Path('$MDP_RESULTS/paper_final')
DSTORED = Path('$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/runs')
FEAT_SHA = '91bb1eb8821aecccd5301dec3fd31a248154dc064c90f96aa8758cc954029e34'
SEEDS = (42, 43, 44); DS = (('cbis_ddsm', 'cbis_test', 'CBIS-DDSM'), ('bcdr', 'bcdr_test', 'BCDR'))
NAME = {'A': 'Real', 'M1': 'Real, matched schedule', 'C': 'Mixed', 'CPERM': 'Mixed, shuffled labels'}
EXPECT = {'A': dict(N=1104, q=1 / 9, sigma=4.3359375, steps=2700), 'M1': dict(N=1104, q=1 / 33, sigma=2.34375, steps=9900),
          'C': dict(N=4104, q=1 / 33, sigma=2.34375, steps=9900), 'CPERM': dict(N=4104, q=1 / 33, sigma=2.34375, steps=9900)}
CONTRASTS = (('C', 'A'), ('C', 'M1'), ('C', 'CPERM'), ('A', 'CPERM'))


def dino_dirs(arm, lr, s):
    """(best-checkpoint dir, final-epoch dir, provenance note)"""
    if lr == '1e-5':
        if arm == 'CPERM':
            d = PF / f'task5_dinov3_missing_arms/runs/DINOV3_CPERM_eps6_seed{s}'; return d, d, 'accepted Task-5 run'
        n = {'A': 'real_vits16_mlp_head_dp', 'C': 'realsyn_vits16_mlp_head_dp', 'M1': 'M1_real_bs34_vits16_mlp_head_dp'}[arm]
        return DSTORED / f'DINOV3_{n}_eps6_seed{s}', PF / f'task2_predictions_final_epoch/dinov3_runs/DINOV3_{n}_eps6_seed{s}', \
            'accepted stored run (best); final epoch from the Task-2 retrain (bit-identical best head except Mixed s42, |dp|<=1.8e-7)'
    n = {'A': 'real', 'C': 'realsyn', 'M1': 'M1_real_bs34', 'CPERM': 'CPERM'}[arm]
    d = X / f'dinov3_runs/DINOV3_{n}_eps6_lr{lr}_seed{s}'; return d, d, 'lr-extension P1 run'


def load_preds(d, final):
    key = {'bcdr_test': 'bcdr', 'cbis_test': 'cbis_ddsm'}; out = {'bcdr': {}, 'cbis_ddsm': {}}
    for r in csv.DictReader(open(Path(d) / ('final_test_predictions.csv' if final else 'test_predictions.csv'))):
        out[key[r['dataset']]][r['relative_path']] = (int(r['gt_malignant']), float(r['p_malignant']))
    return out


def p1(export):
    LRS = ('1e-5', '1e-4', '1e-3', '1e-2'); rows, cfg, P = [], [], {}
    for arm in NAME:
        for lr in LRS:
            for s in SEEDS:
                bd, fd, note = dino_dirs(arm, lr, s)
                tm = json.load(open(bd / 'test_metrics.json')); fm = json.load(open(fd / 'final_test_metrics.json'))
                pb, pf = load_preds(bd, False), load_preds(fd, True); P[(arm, lr, s, 'best')] = pb; P[(arm, lr, s, 'final')] = pf
                row = {'backbone': 'dinov3_vits16', 'eps_target': 6, 'arm_code': arm, 'arm': NAME[arm], 'lr': lr, 'seed': s,
                       'selected_epoch_1based': tm['selected_epoch_0based'] + 1, 'val_auprc_benign_selected': round(tm['val_auprc_benign_selected'], 6),
                       'eps_at_selected_checkpoint': round(tm['epsilon_selected'], 4), 'eps_full_run': round(tm['epsilon_full_run'], 4)}
                worst = 0.0; worst_ben = 0.0; sat = 0
                for ds, k, dn in DS:
                    for m, mk in (('auroc', 'auroc'), ('auprc_mal', 'auprc_malignant'), ('auprc_ben', 'auprc_benign')):
                        row[f'{ds}_{m}'] = round(tm['test'][k][mk], 6)
                        row[f'{ds}_{m}_final_epoch'] = round(fm['test'][k][mk], 6)
                    for pp, src in ((pb, tm), (pf, fm)):
                        ks = sorted(pp[ds]); mm = metrics([pp[ds][x][0] for x in ks], [pp[ds][x][1] for x in ks])
                        worst = max(worst, abs(mm['auroc'] - src['test'][k]['auroc']), abs(mm['auprc_mal'] - src['test'][k]['auprc_malignant']))
                        worst_ben = max(worst_ben, abs(mm['auprc_ben'] - src['test'][k]['auprc_benign']))
                        sat += sum(pp[ds][x][1] in (0.0, 1.0) for x in ks)
                row['VERIFY_auroc_auprcmal_max_abs_diff'] = f'{worst:.1e}'
                row['VERIFY_auprcben_max_abs_diff_1minus_p_vs_trainer'] = f'{worst_ben:.1e}'
                row['n_test_predictions_exactly_0_or_1'] = sat
                row['note_auprc_ben'] = ('reported = trainer value from its benign-probability column; recomputation from 1 - p_malignant '
                                         'loses resolution near saturation' if worst_ben > 1e-6 else '')
                row['source'] = note; rows.append(row)
                # config validation / acceptance
                e = EXPECT[arm]; a = tm.get('args', {})
                lr_rec = a.get('lr', 1e-5 if lr == '1e-5' else None)
                checks = {'N_train': tm['N_train'] == e['N'], 'sample_rate_q': abs(tm['sample_rate'] - e['q']) < 1e-12,
                          'noise_multiplier_sigma': abs(tm['sigma'] - e['sigma']) < 1e-9, 'optimizer_steps': tm['optimizer_steps'] == e['steps'],
                          'clip_C_1.0': tm['max_grad_norm'] == 1.0, 'delta_1e-4': tm['delta'] == 1e-4, 'accountant_rdp': tm['accountant'] == 'rdp',
                          'eps_full_le_target': tm['epsilon_full_run'] <= 6.0 + 1e-9, 'eps_selected_in_gate_[4.5,6.3]': 4.5 <= tm['epsilon_selected'] <= 6.3,
                          'lr_recorded_equals_requested': lr_rec is not None and abs(lr_rec - float(lr)) < 1e-15, 'seed': tm['seed'] == s,
                          'head_params_74306': tm['head_trainable_params'] == 74306, 'features_sha256': tm['features_sha256'] == FEAT_SHA,
                          'test_n_402_1106': tm['test']['cbis_test']['n'] == 402 and tm['test']['bcdr_test']['n'] == 1106,
                          'auroc_and_malignant_auprc_reproduce_from_predictions': worst < 1e-9}
                cfg.append({'arm_code': arm, 'lr': lr, 'seed': s, 'run': bd.name, 'N_train': tm['N_train'], 'q': tm['sample_rate'], 'sigma': tm['sigma'],
                            'steps': tm['optimizer_steps'], 'C': tm['max_grad_norm'], 'delta': tm['delta'], 'eps_full': tm['epsilon_full_run'],
                            'eps_selected': tm['epsilon_selected'], 'lr_recorded': lr_rec, **{f'CHECK_{k}': v for k, v in checks.items()},
                            'ACCEPTED': all(checks.values())})
    # best lr per arm on validation only
    val = {(a, lr): float(np.mean([r['val_auprc_benign_selected'] for r in rows if r['arm_code'] == a and r['lr'] == lr])) for a in NAME for lr in LRS}
    best = {a: max(LRS, key=lambda lr: (val[(a, lr)], -float(lr))) for a in NAME}
    bestj = {'backbone': 'dinov3_vits16', 'eps': 6, 'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
             'candidates': list(LRS), 'val_means': {f'{NAME[a]}@{lr}': round(v, 4) for (a, lr), v in val.items()},
             'best_lr': {NAME[a]: best[a] for a in NAME}, 'best_at_grid_edge': {NAME[a]: best[a] in ('1e-5', '1e-2') for a in NAME}}
    # contrasts
    con = []
    settings = [('OWN_BEST_LR', best)] + [(f'COMMON_LR_{lr}', {a: lr for a in NAME}) for lr in ('1e-3', '1e-2')]
    for label, pick in settings:
        for ck in ('best', 'final'):
            for x, y in CONTRASTS:
                A1 = [P[(x, pick[x], s, ck)] for s in SEEDS]; A2 = [P[(y, pick[y], s, ck)] for s in SEEDS]
                for ds, k, dn in DS:
                    keys = sorted(A1[0][ds]); a1 = [p[ds] for p in A1]; a2 = [p[ds] for p in A2]
                    bp = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=True)
                    bi = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=False) if ds == 'bcdr' else None
                    for m in MET:
                        col = {'auroc': 'auroc', 'auprc_mal': 'auprc_mal', 'auprc_ben': 'auprc_ben'}[m]
                        sfx = '' if ck == 'best' else '_final_epoch'
                        d = np.array([[r for r in rows if r['arm_code'] == x and r['lr'] == pick[x] and r['seed'] == s][0][f'{ds}_{col}{sfx}'] -
                                      [r for r in rows if r['arm_code'] == y and r['lr'] == pick[y] and r['seed'] == s][0][f'{ds}_{col}{sfx}'] for s in SEEDS])
                        mu, sd = d.mean(), d.std(ddof=1); tc = st.t.ppf(0.975, 2)
                        con.append({'lr_setting': label, 'lrs_used': f'{NAME[x]}={pick[x]}, {NAME[y]}={pick[y]}', 'checkpoint': ck,
                                    'contrast': f'{NAME[x]} - {NAME[y]}', 'dataset': dn, 'metric': m, 'per_seed_42_43_44': ' / '.join(f'{v:+.4f}' for v in d),
                                    'mean': round(mu, 4), 'sd_ddof1': round(sd, 4), 'n_seeds_positive': f'{int((d > 0).sum())}/3',
                                    'SEED_T95': f'[{mu - tc * sd / np.sqrt(3):+.4f}, {mu + tc * sd / np.sqrt(3):+.4f}]',
                                    'TEST_BOOT95_IMAGE': f'[{bi[m][1]:+.4f}, {bi[m][2]:+.4f}]' if bi else 'n/a (CBIS: patient bootstrap only)',
                                    'TEST_BOOT95_PATIENT': f'[{bp[m][1]:+.4f}, {bp[m][2]:+.4f}]' + (' (reconstructed patients)' if ds == 'bcdr' else ' (patient IDs)')})
    export.mkdir(parents=True, exist_ok=True)

    def dump(rr, name):
        f = []
        for r in rr:
            f += [k for k in r if k not in f]
        with open(export / name, 'w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=f); w.writeheader(); w.writerows(rr)
    dump(rows, 'P1_DINOV3_PER_RUN.csv'); dump(cfg, 'P1_DINOV3_CONFIG_VALIDATION.csv'); dump(con, 'P1_DINOV3_CONTRASTS.csv')
    json.dump(bestj, open(export / 'P1_DINOV3_BEST_LR.json', 'w'), indent=1)
    return rows, cfg, con, bestj


if __name__ == '__main__':
    block, out = sys.argv[1], Path(sys.argv[2])
    rows, cfg, con, bestj = {'P1': p1}[block](out)
    print('runs', len(rows), 'accepted', sum(c['ACCEPTED'] for c in cfg), '/', len(cfg))
    print(json.dumps(bestj['best_lr']), json.dumps(bestj['val_means']))
    for c in con:
        if c['metric'] == 'auroc' and c['checkpoint'] == 'best':
            print(f"{c['lr_setting']:13s} {c['contrast']:42s} {c['dataset']:9s} {c['mean']:+.4f} {c['n_seeds_positive']} t{c['SEED_T95']} img{c['TEST_BOOT95_IMAGE'][:18]} pat{c['TEST_BOOT95_PATIENT'][:18]}")
