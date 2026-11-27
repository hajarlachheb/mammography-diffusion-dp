#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 0f81b7809e741c98245db1c95db3fab2e7f492d6fd310767c0acc5e6097a4efe
"""Reviewer controls for the eps-1 result: per-lane analysis (CPU, read-only on all runs). Usage: analyze_r_lanes.py <export_root> [R1 R2 R3 R4 R5 R6]
Writes LANE_R1_HELDOUT_SELECTION/, LANE_R2_GRADIENT_SNR/, LANE_R3_FILLER_POOL/, LANE_R4_CLASS_PRIOR/, LANE_R5_CLIPPING_NORM/, LANE_R6_NODP_GRID_EDGE/.
Rules: settings are fixed by the launcher's decision JSONs (validation / SEL benign AUPRC, seeds 42-44; no test metric); this script recomputes
the same selection and reports whether it matches. Contrasts: seed mean, seeds > 0 (42-51 and 45-51 alone where they exist), selected and final
epoch, AUROC / malignant AUPRC (/ benign AUPRC), SEED_T95, TEST_BOOT95_IMAGE (BCDR), TEST_BOOT95_PATIENT; B = 1000, seed 20261109."""
import sys, json, csv, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r_lib as L
from r_lib import Run, contrast, dump, S3, S7, S10, RUNS, ROOT

LA = ROOT / 'launcher'
NAME = {'Real': 'Real', 'RealMatched': 'Real, matched schedule', 'Mixed': 'Mixed', 'FillerReal': 'Real + real filler (VinDr-Mammo masses)',
        'FillerNull': 'Real + content-free filler', 'MixedClassMatched': 'Mixed, class-matched (R4a)', 'RealClassWeighted': 'Real, class-weighted after clipping (R4b)',
        'RealNoDP': 'Real, no DP', 'MixedNoDP': 'Mixed, no DP'}
NB = {'Real': (1104, 128), 'RealMatched': (1104, 34), 'Mixed': (4104, 128), 'FillerReal': (4104, 128), 'FillerNull': (4104, 128), 'MixedClassMatched': (3964, 128),
      'RealClassWeighted': (1104, 128), 'RealNoDP': (1104, 128), 'MixedNoDP': (4104, 128)}
GRID = ('1e-4', '1e-3', '1e-2')
SETS10 = [('seeds 42-51', S10), ('seeds 45-51 only', S7)]


def new(lane, arm, eps, lr, s, C=None, **kw):
    d = RUNS / lane / (f'{arm}_eps{eps}_lr{lr}' + (f'_C{C:g}' if C not in (None, 1.0) else '') + f'_seed{s}')
    return Run(d, arm, eps, lr, s, name=NAME[arm], source=f'reviewer-control run (Lane {lane})', **kw) if (d / 'test_metrics_final.json').exists() else None


def acc(arm, lr, s, **kw):
    d = L.acc_eps1(arm, lr, s)
    return Run(d, arm, 1, lr, s, name=NAME[arm], source='accepted eps-1 run', **kw) if (d / 'test_metrics_final.json').exists() else None


def val_means(R, keys):
    """R: dict key -> {seed: Run}; seed-mean selection metric over seeds 42-44"""
    return {k: float(np.mean([R[k][s].val_selected() for s in S3])) for k in keys if all(s in R[k] for s in S3)}


def copy_meta(d, lane, decisions):
    for f in decisions:
        if (LA / f).exists():
            shutil.copy(LA / f, d / f)
    g = RUNS / lane / ('GATE_RealNoDP_epsnone_lr1e-2_seed42' if lane == 'R6' else 'GATE_Real_eps1_lr1e-3_seed42') / 'GATE_REPRODUCTION_CHECK.json'
    if g.exists():
        j = json.load(open(g)); j['reference'] = Path(j['reference']).name; j['trainer'] = Path(j['trainer']).name
        json.dump(j, open(d / f'GATE_{lane}.json', 'w'), indent=1)


def finish(d, rows, cfg, con, best, valtab):
    dump(rows, d / 'PER_RUN.csv'); dump(cfg, d / 'CONFIG_VALIDATION.csv'); dump(con, d / 'CONTRASTS.csv'); dump(valtab, d / 'VALIDATION_BY_ARM_AND_SETTING.csv')
    json.dump(best, open(d / ('BEST_SETTING.json' if 'best_setting' in best else 'BEST_LR.json'), 'w'), indent=1)
    na = sum(c['ACCEPTED'] for c in cfg)
    print(f'== {d.name}: runs {len(rows)}, accepted {na}/{len(cfg)}')
    for c in cfg:
        if not c['ACCEPTED']:
            print('  NOT ACCEPTED', c['run'], [k for k, v in c.items() if k.startswith('CHECK_') and v is False])
    print('  best', json.dumps(best.get('best_lr') or best.get('best_setting')), '| edge', json.dumps(best.get('best_at_grid_edge')))
    L.show(con)


def lr_lane(lane, arm, dec_name, extra=None):
    """generic grid (3 lr x seeds 42-44) + 7 seeds at the decided lr for one new arm; returns runs dict lr -> {seed: Run}, decision, cfg rows"""
    R = {lr: {s: new(lane, arm, 1, lr, s) for s in S10} for lr in GRID}
    R = {lr: {s: r for s, r in v.items() if r is not None} for lr, v in R.items()}
    vm = val_means(R, GRID); dec = json.load(open(LA / dec_name)) if (LA / dec_name).exists() else None
    best = max(vm, key=lambda lr: (vm[lr], -float(lr))) if len(vm) == 3 else None
    cfg = [r.config(*NB[arm], extra_checks=extra(r) if extra else None) for lr in GRID for r in R[lr].values()]
    return R, vm, best, dec, cfg


# ------------------------------------------------------------------ R1
def lane_r1(ex):
    d = ex / 'LANE_R1_HELDOUT_SELECTION'; d.mkdir(parents=True, exist_ok=True)
    split = {r['patient_id']: r['split'] for r in csv.DictReader(open(ROOT / 'private/R1_SPLIT_PRIVATE.csv'))}
    any_run = Run(RUNS / 'R1/GATE_Real_eps1_lr1e-3_seed42', 'Real', 1, '1e-3', 42)
    rep = {k for k in any_run.P['best']['cbis_ddsm'] if split[L.patient_of(k)] == 'REP'}; sel = set(any_run.P['best']['cbis_ddsm']) - rep
    arms = ('Real', 'RealMatched', 'Mixed'); R = {}
    for a in arms:
        for lr in GRID:
            R[(a, lr)] = {s: r for s in S10 if (r := new('R1', a, 1, lr, s, cbis_keys=rep)) is not None}
    vm = val_means(R, R.keys()); dec = json.load(open(LA / 'DECISION_R1_best_lr.json'))
    best = {a: max(GRID, key=lambda lr: (vm[(a, lr)], -float(lr))) for a in arms}
    rows, cfg = [], []
    for (a, lr), v in R.items():
        for s, r in v.items():
            ref = L.acc_eps1(a, lr, s); same = None
            if (ref / 'final_epoch/predictions_bcdr_test_metrics.csv').exists():
                same = all(max(abs(r.P['final'][ds][k][1] - p[k][1]) for k in p) == 0.0 for ds, _ in L.DSN for p in [L.load_swin_preds(ref / 'final_epoch', ds)])
            rows.append({**r.row(), 'cbis_subset': f'REP ({len(rep)} images)', 'selection_set': f'SEL ({len(sel)} images)'})
            cfg.append(r.config(*NB[a], extra_checks={'validation_folder_is_SEL': r.tr['rc_args']['val_data_path'].endswith('data/r1_sel'),
                                                      **({'final_head_predictions_identical_to_accepted_run_same_arm_lr_seed': same} if same is not None else {})}))
    con = []
    pick = lambda a: R[(a, best[a])]
    for x, y in (('Mixed', 'Real'), ('Mixed', 'RealMatched'), ('RealMatched', 'Real')):
        con += contrast('R1_SEL_SELECTED', 'lr and checkpoint chosen on SEL; lrs: ' + ', '.join(f'{NAME[a]}={best[a]}' for a in (x, y)), pick(x), pick(y), seed_sets=SETS10)
    # reference: the accepted runs (lr and checkpoint chosen on the 192 validation images), scored on the same REP patients
    A = {a: {s: r for s in S10 if (r := acc(a, '1e-3', s, cbis_keys=rep)) is not None} for a in arms}
    for x, y in (('Mixed', 'Real'), ('Mixed', 'RealMatched'), ('RealMatched', 'Real')):
        con += contrast('R1_REFERENCE_ACCEPTED', 'accepted runs (validation-selected, lr 1e-3), same REP patients', A[x], A[y], seed_sets=SETS10)
    bj = {'backbone': 'swin_t', 'eps': 1, 'selection_set': 'SEL = half of the CBIS-DDSM test patients (seed 20261114); replaces the validation set for lr and checkpoint choice',
          'seeds_used_for_selection': list(S3), 'rule': 'highest seed-mean SEL benign AUPRC at the selected checkpoint (eps window rule); REP and BCDR not used',
          'candidates': list(GRID), 'val_means': {f'{NAME[a]}@{lr}': round(v, 4) for (a, lr), v in vm.items()}, 'best_lr': {NAME[a]: best[a] for a in arms},
          'best_at_grid_edge': {NAME[a]: best[a] in (GRID[0], GRID[-1]) for a in arms}, 'launcher_decision_matches': {a: dec['best_lr'][a] == best[a] for a in arms},
          'launcher_decided_at': dec['decided_at'], 'SEL_images': len(sel), 'REP_images': len(rep)}
    vt = [{'arm': NAME[a], **{f'lr_{lr}': round(vm[(a, lr)], 4) for lr in GRID}, 'selection_metric': 'SEL benign AUPRC', 'best': best[a], 'best_at_grid_edge': best[a] in (GRID[0], GRID[-1])} for a in arms]
    shutil.copy(ROOT / 'private/R1_SPLIT_PATIENT_HASHES.csv', d / 'R1_SPLIT_PATIENT_HASHES.csv'); shutil.copy(ROOT / 'private/R1_SPLIT_SUMMARY.json', d / 'R1_SPLIT_SUMMARY.json')
    # when did test evaluation first exist on disk relative to the decision
    ev = sorted((RUNS / 'R1').glob('*_seed4[234]/test_metrics.json'), key=lambda p: p.stat().st_mtime)
    ev = [p for p in ev if not p.parent.name.startswith('GATE')]
    import datetime
    bj['first_test_evaluation_of_a_grid_run_written_at'] = datetime.datetime.fromtimestamp(ev[0].stat().st_mtime).isoformat() if ev else None
    copy_meta(d, 'R1', ['DECISION_R1_best_lr.json']); finish(d, rows, cfg, con, bj, vt)


# ------------------------------------------------------------------ R2
def lane_r2(ex):
    d = ex / 'LANE_R2_GRADIENT_SNR'; d.mkdir(parents=True, exist_ok=True)
    arms = ('Real', 'RealMatched', 'Mixed'); rows, cfg, per_epoch, per_run, ident = [], [], [], [], []
    COLS = ('sum_clipped_norm', 'noise_norm', 'ratio', 'cosine_noisy_vs_clean', 'n_sampled_records')
    for eps in (1, 6):
        for a in arms:
            for s in S3:
                r = new('R2', a, eps, '1e-3', s)
                if r is None:
                    continue
                ck = json.load(open(r.d / 'R2_BIT_IDENTITY_CHECK.json'))
                ident.append({'eps_target': eps, 'arm': NAME[a], 'seed': s, 'accepted_run': Path(ck['reference']).name, 'max_abs_dp_selected_head': ck['max_abs_prob_diff_selected_head'],
                              'max_abs_dp_final_head': ck['max_abs_prob_diff_final_head'], 'eps_history_identical': ck['eps_history_identical'],
                              'selected_epoch_new_old': '/'.join(map(str, ck['selected_epoch_new_old'])), 'BIT_IDENTICAL': ck['REPRODUCES']})
                rows.append(r.row()); c = r.config(*NB[a], extra_checks={'logging_did_not_change_trajectory (max |dp| = 0 vs accepted run)': ck['REPRODUCES']}); cfg.append(c)
                z = np.load(r.d / 'r2_step_log.npz'); st_ = z['steps']; spe = int(z['steps_per_epoch']); assert st_.shape[0] == spe * 300, (r.d, st_.shape)
                ep = st_.reshape(300, spe, 5)
                for e in range(300):
                    row = {'eps_target': eps, 'arm': NAME[a], 'seed': s, 'epoch_1based': e + 1, 'steps': spe}
                    for i, cn in enumerate(COLS):
                        v = ep[e, :, i]; q1, q2, q3 = np.percentile(v, [25, 50, 75])
                        row.update({f'{cn}_mean': float(v.mean()), f'{cn}_median': float(q2), f'{cn}_q25': float(q1), f'{cn}_q75': float(q3)})
                    per_epoch.append(row)
                n_exp = c['N_train'] * c['q']
                per_run.append({'eps_target': eps, 'arm': NAME[a], 'seed': s, 'steps': st_.shape[0], 'sigma': c['sigma'], 'C': c['C'], 'expected_records_per_step': n_exp,
                                'ACCOUNTING_sigma_over_records_per_step': c['sigma'] / n_exp,
                                **{f'run_mean_{cn}': float(st_[:, i].mean()) for i, cn in enumerate(COLS)},
                                'run_mean_noise_over_sum_clipped (measured counterpart of sigma*C*sqrt(d) / ||sum||)': float((st_[:, 1] / np.maximum(st_[:, 0], 1e-30)).mean()),
                                'run_mean_sum_clipped_norm_per_record': float((st_[:, 0] / np.maximum(st_[:, 4], 1)).mean()),
                                'sigma_C_sqrt_d': r.tr['grad_diag'][0]['sigma_C_sqrt_d'], 'clip_fraction_run_mean': float(np.mean([g['clip_fraction'] for g in r.tr['grad_diag']]))})
    by_arm = []
    for eps in (1, 6):
        for a in arms:
            rr = [x for x in per_run if x['eps_target'] == eps and x['arm'] == NAME[a]]
            if rr:
                by_arm.append({'eps_target': eps, 'arm': NAME[a], 'n_runs': len(rr), **{k: float(np.mean([x[k] for x in rr])) for k in rr[0] if k not in ('eps_target', 'arm', 'seed')}})
    con = []
    for eps in (1, 6):
        g = {x['arm']: x for x in by_arm if x['eps_target'] == eps}
        for x, y in (('Mixed', 'Real'), ('Mixed', 'RealMatched'), ('RealMatched', 'Real')):
            if NAME[x] in g and NAME[y] in g:
                gx, gy = g[NAME[x]], g[NAME[y]]
                con.append({'block': 'R2_SNR', 'eps_target': eps, 'contrast': f'{NAME[x]} / {NAME[y]} (ratio of arm means, seeds 42-44)',
                            'ACCOUNTING_sigma_over_records_ratio': gx['ACCOUNTING_sigma_over_records_per_step'] / gy['ACCOUNTING_sigma_over_records_per_step'],
                            'MEASURED_signal_to_noise_ratio (||sum clipped|| / ||noise||)': gx['run_mean_ratio'] / gy['run_mean_ratio'],
                            'MEASURED_cosine_noisy_vs_clean_ratio': gx['run_mean_cosine_noisy_vs_clean'] / gy['run_mean_cosine_noisy_vs_clean'],
                            'MEASURED_sum_clipped_norm_ratio': gx['run_mean_sum_clipped_norm'] / gy['run_mean_sum_clipped_norm'],
                            'MEASURED_noise_norm_ratio': gx['run_mean_noise_norm'] / gy['run_mean_noise_norm'],
                            'note': 'test metrics of these runs are bit-identical to the accepted runs; see the accepted eps-1 follow-up / Task 1 for accuracy contrasts'})
    dump(per_epoch, d / 'SNR_PER_EPOCH.csv'); dump(per_run, d / 'SNR_PER_RUN.csv'); dump(by_arm, d / 'SNR_BY_ARM.csv'); dump(ident, d / 'BIT_IDENTITY_CHECK.csv')
    bj = {'best_lr': {NAME[a]: '1e-3' for a in arms}, 'note': 'no selection in this lane: lr 1e-3 is the accepted tuned lr (eps 1: DECISION_A1_best_lr.json of the eps-1 follow-up; eps 6: Task 1)',
          'all_18_runs_bit_identical_to_accepted': len(ident) == 18 and all(x['BIT_IDENTICAL'] for x in ident), 'n_runs': len(ident), 'STOP_R2_written': (LA / 'STOP_R2').exists()}
    copy_meta(d, 'R2', []); finish(d, rows, cfg, con, bj, by_arm)
    for x in by_arm:
        print(f"  eps{x['eps_target']} {x['arm'][:24]:24s} sigma/records {x['ACCOUNTING_sigma_over_records_per_step']:.4f} | ||sum|| {x['run_mean_sum_clipped_norm']:.2f} noise {x['run_mean_noise_norm']:.0f} "
              f"SNR {x['run_mean_ratio']:.5f} cos {x['run_mean_cosine_noisy_vs_clean']:.5f} n {x['run_mean_n_sampled_records']:.1f} clip {x['clip_fraction_run_mean']:.3f}")


# ------------------------------------------------------------------ R3 / R4
def comparators():
    return {a: {s: r for s in S10 if (r := acc(a, '1e-3', s)) is not None} for a in ('Real', 'RealMatched', 'Mixed')}


def lane_r3(ex):
    d = ex / 'LANE_R3_FILLER_POOL'; d.mkdir(parents=True, exist_ok=True); A = comparators(); rows, cfg, con, vt = [], [], [], []; bj = {'best_lr': {}, 'best_at_grid_edge': {}, 'val_means': {}}
    for key, arm, dec_name in (('R3a', 'FillerReal', 'DECISION_R3A_best_lr.json'), ('R3b', 'FillerNull', 'DECISION_R3B_best_lr.json')):
        if not (LA / dec_name).exists():
            continue
        R, vm, best, dec, c = lr_lane('R3', arm, dec_name); cfg += c
        rows += [r.row() for lr in GRID for r in R[lr].values()]
        F = R[best]
        for X, Y in ((F, A['Real']), (A['Mixed'], F), (F, A['RealMatched'])):
            con += contrast(key.upper(), f'{NAME[arm]} at its best lr {best}; accepted arms at lr 1e-3', X, Y, seed_sets=SETS10)
        bj['best_lr'][NAME[arm]] = best; bj['best_at_grid_edge'][NAME[arm]] = best in (GRID[0], GRID[-1]); bj['val_means'].update({f'{NAME[arm]}@{lr}': round(v, 4) for lr, v in vm.items()})
        bj.setdefault('launcher_decision_matches', {})[NAME[arm]] = dec['best_lr'][arm] == best
        vt.append({'arm': NAME[arm], **{f'lr_{lr}': round(vm[lr], 4) for lr in GRID}, 'selection_metric': 'validation benign AUPRC', 'best': best, 'best_at_grid_edge': best in (GRID[0], GRID[-1])})
    for a in ('Real', 'RealMatched', 'Mixed'):
        vt.append({'arm': NAME[a] + ' (accepted eps-1 follow-up, reference)', **{f'lr_{lr}': round(float(np.mean([acc(a, lr, s).val_selected() for s in S3])), 4) for lr in GRID},
                   'selection_metric': 'validation benign AUPRC', 'best': '1e-3', 'best_at_grid_edge': False})
    bj.update({'backbone': 'swin_t', 'eps': 1, 'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint, seeds 42-44; test metrics not used',
               'accepted_comparators': 'Real, Real matched schedule, Mixed at lr 1e-3 (accepted eps-1 follow-up, seeds 42-51)'})
    for f in ('R3A_FILLER_SUMMARY.json', 'R3B_FILLER_SUMMARY.json'):
        if (ROOT / 'private' / f).exists():
            shutil.copy(ROOT / 'private' / f, d / f)
    copy_meta(d, 'R3', ['DECISION_R3A_best_lr.json', 'DECISION_R3B_best_lr.json']); finish(d, rows, cfg, con, bj, vt)


def lane_r4(ex):
    d = ex / 'LANE_R4_CLASS_PRIOR'; d.mkdir(parents=True, exist_ok=True); A = comparators(); rows, cfg, con, vt = [], [], [], []; bj = {'best_lr': {}, 'best_at_grid_edge': {}, 'val_means': {}}
    w = json.load(open(LA / 'R4B_CONFIG.json'))
    for key, arm, dec_name, pairs, extra in (
            ('R4A', 'MixedClassMatched', 'DECISION_R4A_best_lr.json', (('F', 'Real'), ('Mixed', 'F')), None),
            ('R4B', 'RealClassWeighted', 'DECISION_R4B_best_lr.json', (('Mixed', 'F'), ('F', 'Real')),
             lambda r: {'postclip_class_weights_flag': r.tr['rc_args'].get('r_postclip_class_weights') == w['flags'][1]})):
        if not (LA / dec_name).exists():
            continue
        R, vm, best, dec, c = lr_lane('R4', arm, dec_name, extra); cfg += c
        rows += [r.row() for lr in GRID for r in R[lr].values()]
        F = R[best]
        for x, y in pairs:
            con += contrast(key, f'{NAME[arm]} at its best lr {best}; accepted arms at lr 1e-3', F if x == 'F' else A[x], F if y == 'F' else A[y], seed_sets=SETS10)
        bj['best_lr'][NAME[arm]] = best; bj['best_at_grid_edge'][NAME[arm]] = best in (GRID[0], GRID[-1]); bj['val_means'].update({f'{NAME[arm]}@{lr}': round(v, 4) for lr, v in vm.items()})
        bj.setdefault('launcher_decision_matches', {})[NAME[arm]] = dec['best_lr'][arm] == best
        vt.append({'arm': NAME[arm], **{f'lr_{lr}': round(vm[lr], 4) for lr in GRID}, 'selection_metric': 'validation benign AUPRC', 'best': best, 'best_at_grid_edge': best in (GRID[0], GRID[-1])})
    bj.update({'backbone': 'swin_t', 'eps': 1, 'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint, seeds 42-44; test metrics not used',
               'accepted_comparators': 'Real and Mixed at lr 1e-3 (accepted eps-1 follow-up, seeds 42-51)'})
    j = json.load(open(ROOT / 'private/R4_INPUTS.json')); json.dump(j, open(d / 'R4_INPUTS.json', 'w'), indent=1)
    copy_meta(d, 'R4', ['DECISION_R4A_best_lr.json', 'DECISION_R4B_best_lr.json']); finish(d, rows, cfg, con, bj, vt)


# ------------------------------------------------------------------ R5
def lane_r5(ex):
    d = ex / 'LANE_R5_CLIPPING_NORM'; d.mkdir(parents=True, exist_ok=True); CS = (0.1, 0.5, 1.0, 5.0); arms = ('Real', 'Mixed'); R = {}
    for a in arms:
        for c in CS:
            for lr in GRID:
                rr = {s: (acc(a, lr, s) if c == 1.0 else new('R5', a, 1, lr, s, C=c, extra={'C': c})) for s in S10}
                R[(a, c, lr)] = {s: r for s, r in rr.items() if r is not None}
                for r in R[(a, c, lr)].values():
                    r.extra = {'C': c}
    vm = val_means(R, R.keys()); dec = json.load(open(LA / 'DECISION_R5_best_setting.json'))
    best = {a: max([(c, lr) for c in CS for lr in GRID], key=lambda k: (vm[(a,) + k], k[0] == 1.0, -float(k[1]))) for a in arms}
    rows = [r.row() for k, v in R.items() if k[1] != 1.0 for r in v.values()]
    cfg = [r.config(*NB[k[0]], C=k[1]) for k, v in R.items() if k[1] != 1.0 for r in v.values()]
    con = []
    lab = lambda a: f'{NAME[a]}: C={best[a][0]:g}, lr={best[a][1]}'
    X, Y = R[('Mixed',) + best['Mixed']], R[('Real',) + best['Real']]
    con += contrast('R5_OWN_BEST_C_LR', lab('Mixed') + '; ' + lab('Real'), X, Y, seed_sets=SETS10 if len(set(X) & set(Y)) == 10 else [('seeds 42-44', S3)])
    for c in CS:      # every C at lr 1e-3, for the shape of the dependence (seeds 42-44; C = 1: accepted runs)
        con += contrast('R5_COMMON_C_LR_1e-3', f'both arms C={c:g}, lr=1e-3', R[('Mixed', c, '1e-3')], R[('Real', c, '1e-3')], seed_sets=[('seeds 42-44', S3)], cks=('best',))
    bj = {'backbone': 'swin_t', 'eps': 1, 'seeds_used_for_selection': list(S3),
          'rule': 'best (C, lr) per arm = highest seed-mean validation benign AUPRC at the selected checkpoint over C {0.1, 0.5, 1 (accepted), 5} x lr {1e-4, 1e-3, 1e-2}; ties -> C = 1, then lower lr; test metrics not used',
          'val_means': {f'{NAME[a]}@C{c:g}@{lr}': round(v, 4) for (a, c, lr), v in vm.items()},
          'best_setting': {NAME[a]: {'C': best[a][0], 'lr': best[a][1]} for a in arms}, 'best_C_changed_from_1': {NAME[a]: best[a][0] != 1.0 for a in arms},
          'best_at_grid_edge': {NAME[a]: {'C': best[a][0] in (0.1, 5.0), 'lr': best[a][1] in (GRID[0], GRID[-1])} for a in arms},
          'launcher_decision_matches': {a: (dec['best_setting'][a]['C'], dec['best_setting'][a]['lr']) == best[a] for a in arms},
          'sigma_note': 'the noise multiplier depends only on (q, steps, eps, delta), so it is the same for every C; the noise std is sigma * C'}
    vt = [{'arm': NAME[a], 'C': c, **{f'lr_{lr}': round(vm[(a, c, lr)], 4) for lr in GRID}, 'selection_metric': 'validation benign AUPRC', 'source': 'accepted runs' if c == 1.0 else 'Lane R5',
           'contains_best': best[a][0] == c} for a in arms for c in CS]
    copy_meta(d, 'R5', ['DECISION_R5_best_setting.json']); finish(d, rows, cfg, con, bj, vt)


# ------------------------------------------------------------------ R6
def lane_r6(ex):
    d = ex / 'LANE_R6_NODP_GRID_EDGE'; d.mkdir(parents=True, exist_ok=True); arms = ('RealNoDP', 'MixedNoDP'); LRS = ('1e-5', '1e-4', '1e-3', '1e-2', '1e-1')
    RC = Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs'); R = {}
    def src(a, lr, s):
        if lr == '1e-1':
            return new('R6', a, 'none', lr, s)
        if lr == '1e-5':   # accepted A_INF / C_INF: selected head only (final-epoch head lives in Task 2b; not needed here)
            p = RC / f"{'A' if a == 'RealNoDP' else 'C'}_INF_seed{s}"
            return Run(p, a, 'none', lr, s, name=NAME[a], source='accepted no-DP run (reviewer controls 2026-11-09)')
        return Run(L.FU / f'{a}_epsnone_lr{lr}_seed{s}', a, 'none', lr, s, name=NAME[a], source='accepted no-DP run (eps-1 follow-up Lane C)')
    for a in arms:
        for lr in LRS:
            R[(a, lr)] = {s: r for s in S3 if (r := src(a, lr, s)) is not None}
    vm = val_means(R, R.keys()); dec = json.load(open(LA / 'DECISION_R6_best_lr.json'))
    best = {a: max(LRS, key=lambda lr: (vm[(a, lr)], -float(lr))) for a in arms}
    rows = [r.row() for a in arms for r in R[(a, '1e-1')].values()]; cfg = [r.config(*NB[a]) for a in arms for r in R[(a, '1e-1')].values()]
    con = contrast('R6_OWN_BEST_LR', ', '.join(f'{NAME[a]}={best[a]}' for a in arms), R[('MixedNoDP', best['MixedNoDP'])], R[('RealNoDP', best['RealNoDP'])], seed_sets=[('seeds 42-44', S3)])
    con += contrast('R6_COMMON_LR_1e-1', 'both arms lr 1e-1', R[('MixedNoDP', '1e-1')], R[('RealNoDP', '1e-1')], seed_sets=[('seeds 42-44', S3)])
    con += contrast('R6_COMMON_LR_1e-2 (previous best, reference)', 'both arms lr 1e-2', R[('MixedNoDP', '1e-2')], R[('RealNoDP', '1e-2')], seed_sets=[('seeds 42-44', S3)])
    bj = {'backbone': 'swin_t', 'eps': 'none (no classifier DP)', 'seeds_used_for_selection': list(S3), 'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
          'candidates': list(LRS), 'val_means': {f'{NAME[a]}@{lr}': round(v, 4) for (a, lr), v in vm.items()}, 'best_lr': {NAME[a]: best[a] for a in arms},
          'best_at_grid_edge': {NAME[a]: best[a] in ('1e-5', '1e-1') for a in arms}, 'lr_1e-1_wins': {NAME[a]: best[a] == '1e-1' for a in arms},
          'launcher_decision_matches': {a: dec['best_lr'][a] == best[a] for a in arms}}
    vt = [{'arm': NAME[a], **{f'lr_{lr}': round(vm[(a, lr)], 4) for lr in LRS}, 'selection_metric': 'validation benign AUPRC', 'best': best[a], 'best_at_grid_edge': best[a] in ('1e-5', '1e-1')} for a in arms]
    copy_meta(d, 'R6', ['DECISION_R6_best_lr.json']); finish(d, rows, cfg, con, bj, vt)


if __name__ == '__main__':
    ex = Path(sys.argv[1]); lanes = sys.argv[2:] or ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']
    L.access_log(f"analyze_r_lanes lanes={','.join(lanes)} export={ex}: reads test metrics / predictions of all runs of these lanes")
    for ln in lanes:
        {'R1': lane_r1, 'R2': lane_r2, 'R3': lane_r3, 'R4': lane_r4, 'R5': lane_r5, 'R6': lane_r6}[ln](ex)
