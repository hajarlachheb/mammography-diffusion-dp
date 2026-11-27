#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: e6dca125917b50bb9616f3b6a4e92127a37b78411fc5da5daa5c954436301efe
"""[eps1_followup copy of lr_tuning_extension/scripts/analyze_lr_extension_swin.py; changes marked FU] lr-tuning extension, Swin-T blocks (CPU, read-only on all runs). Usage: analyze_lr_extension_swin.py <export_dir>

Blocks: P2 (eps 1 / 60, Real + Mixed, lr 1e-5 accepted, 1e-4, 1e-3, + 1e-2 at eps 60), P2b (RealMatched eps 1;
eps 60 not run), P3 (eps 6, lr 1e-3, seeds 45-51 + Task-1 seeds 42-44 = 10 seeds), P4 (SynOnlyDP / SynOnlyNP / SynPreDPFT
at lr 1e-3 vs their accepted lr 1e-5 runs), P5 (Task 6: eps 6, lr 1e-5, seeds 45-51; 10 seeds with the accepted 42-44).

Rules (same as P1):
  * best lr per arm = highest seed-mean VALIDATION benign AUPRC at the selected checkpoint, seeds 42-44, over every lr run
    for that arm and eps. Test metrics are never used for lr or checkpoint choice.
  * selected checkpoint = the accepted rule (max val benign AUPRC with eps in [0.75, 1.05] x target).
  * every contrast is reported under labelled lr settings: OWN_BEST_LR, COMMON_LR_<lr>.
  * SEED_T95 (df = n-1), TEST_BOOT95_IMAGE (BCDR only), TEST_BOOT95_PATIENT (CBIS patient IDs / BCDR reconstructed
    patients); B = 1000, seed 20261109.
  * reported metrics = the evaluator's stored values; AUROC + malignant AUPRC re-verified from per-image predictions.
    Per-image predictions are NOT exported.
"""
import csv, json, re, sys, glob
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts')
from rc_stats import load_swin_preds
from rc_stats_fast import metrics, paired_bootstrap_all, MET
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

X = Path('$MDP_RESULTS/paper_final/lr_tuning_extension'); SR = X / 'swin_runs'
PF = Path('$MDP_RESULTS/paper_final')
DSN = (('cbis_ddsm', 'CBIS-DDSM'), ('bcdr', 'BCDR'))
NAME = {'A': 'Real', 'C': 'Mixed', 'M1': 'Real, matched schedule', 'CPERM': 'Mixed, shuffled labels',
        'SYNONLY_DP': 'Synthetic only, DP', 'SYNONLY_NP': 'Synthetic only, no DP (non-private reference)',
        'SYNPRE_DPFT': 'Synthetic pretrain (no DP) + DP fine-tune on real',
        'A_NP': 'Real, no DP', 'C_NP': 'Mixed, no DP', 'A6': 'Real, DP eps 6', 'C6': 'Mixed, DP eps 6'}   # FU
NEWNAME = {'A': 'Real', 'C': 'Mixed', 'M1': 'RealMatched', 'CPERM': 'MixedShuffled', 'SYNONLY_DP': 'SynOnlyDP',
           'SYNONLY_NP': 'SynOnlyNP', 'SYNPRE_DPFT': 'SynPreDPFT', 'A_NP': 'RealNoDP', 'C_NP': 'MixedNoDP'}   # FU
# expected DP schedule per (arm, eps): N, q, sigma, steps/epoch, divisor
SCHED = {'A': (1104, 1 / 9, 9, 122), 'SYNPRE_DPFT': (1104, 1 / 9, 9, 122), 'M1': (1104, 1 / 33, 33, 33),
         'C': (4104, 1 / 33, 33, 124), 'CPERM': (4104, 1 / 33, 33, 124), 'SYNONLY_DP': (3000, 1 / 24, 24, 125)}
SIGMA = {('A', 1): 20.3125, ('A', 6): 4.3359375, ('A', 60): 0.9613037109375,
         ('C', 1): 10.625, ('C', 6): 2.34375, ('C', 60): 0.6830978393554688,
         ('SYNONLY_DP', 6): 2.71484375}
sig = lambda arm, e: SIGMA[({'SYNPRE_DPFT': 'A', 'M1': 'C', 'CPERM': 'C'}.get(arm, arm), e)]

T2A = {}
for r in csv.DictReader(open(PF / 'task2_predictions_final_epoch/T2a_RUN_INVENTORY_AND_BEST_CHECKPOINT_METRICS.csv')):
    if r['backbone'] == 'swin_t':
        T2A[(r['arm_code'], r['epsilon_target'], int(r['seed']))] = Path(r['run_dir'])
T2F = PF / 'task2_predictions_final_epoch/final_epoch'


def locate(arm, eps, lr, s):
    """-> best_dir, best_metrics_json, final_dir|None, final_metrics_json|None, provenance"""
    e = str(eps); n = NEWNAME[arm]
    new = SR / f'{n}_eps{e}_lr{lr}_seed{s}'
    if (new / 'test_metrics_final.json').exists() and not (lr == '1e-5' and arm in ('A', 'C') and e in ('1', '60')):
        return new, new / 'test_metrics.json', new / 'final_epoch', new / 'test_metrics_final.json', 'lr-extension run'
    if e == '6' and lr in ('1e-4', '1e-3', '1e-2') and s <= 44 and arm in ('A', 'C', 'M1', 'CPERM'):
        d = PF / f'task1_lr_check/runs/{n}_lr{lr}_eps6_seed{s}'
        return d, d / 'test_metrics.json', d / 'final_epoch', d / 'test_metrics_final.json', 'Task 1 run'
    if e == '6' and lr == '1e-5' and s >= 45:
        d = PF / f'task6_more_seeds/runs/{n}_lr1e-5_eps6_seed{s}'
        return d, d / 'test_metrics.json', d / 'final_epoch', d / 'test_metrics_final.json', 'Task 6 run'
    if lr == '1e-5':
        key = ({'A_NP': 'A_INF', 'C_NP': 'C_INF'}.get(arm, arm), 'none' if arm in ('SYNONLY_NP', 'A_NP', 'C_NP') else e, s); d = T2A[key]   # FU
        if e in ('1', '60'):
            g = SR / f'{n}_eps{e}_lr1e-5_seed{s}'   # gate rerun (bit-identical to d): provides the final-epoch head
            if (g / 'test_metrics_final.json').exists():
                return d, d / 'test_metrics.json', g / 'final_epoch', g / 'test_metrics_final.json', 'accepted Stage 2 run (final epoch from bit-identical gate rerun)'
            return d, d / 'test_metrics.json', None, None, 'accepted Stage 2 run (no final-epoch head stored)'
        if arm in ('A', 'C', 'M1'):
            r = PF / f'task2_retrain_final_epoch/runs/{n}_lr1e-5_eps6_seed{s}'
            return d, d / 'test_metrics.json', r / 'final_epoch', r / 'test_metrics_final.json', 'accepted run (final epoch from bit-identical Task 2 retrain)'
        fn = {'A_NP': f'A_INF_seed{s}', 'C_NP': f'C_INF_seed{s}', 'CPERM': f'CPERM_eps6_seed{s}',   # FU 'SYNONLY_DP': f'SYNONLY_DP_eps6_seed{s}', 'SYNONLY_NP': f'SYNONLY_NP_seed{s}',
              'SYNPRE_DPFT': f'SYNPRE_DPFT_eps6_seed{s}'}[arm]
        return d, d / 'test_metrics.json', T2F / fn, T2F / fn / 'test_metrics.json', 'accepted reviewer-control run (final epoch from Task 2b)'
    raise FileNotFoundError((arm, eps, lr, s))


def stored(f):
    j = json.load(open(f))
    return {ds: {'auroc': j['datasets'][ds]['malignant']['auc_roc'], 'auprc_mal': j['datasets'][ds]['malignant']['auc_prc'],
                 'auprc_ben': j['datasets'][ds]['benign']['auc_prc'], 'n': j['datasets'][ds]['malignant']['test_samples']} for ds, _ in DSN}


def logs_of(d):
    return [Path(p) for p in glob.glob(str(d / '*.log')) + glob.glob(str(d / 'logs' / '*')) if Path(p).is_file()]


def rdp_eps(q, sigma, steps, delta=1e-4):
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [128, 256, 512]
    return float(get_privacy_spent(orders=orders, rdp=compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=orders), delta=delta)[0])


ROWS, CFG, P = {}, [], {}


def register(arm, eps, lr, s):
    k = (arm, str(eps), lr, s)
    if k in ROWS:
        return ROWS[k]
    bd, bj, fd, fj, prov = locate(arm, eps, lr, s)
    tm = json.load(open(bj)); tr = json.load(open(bd / 'training_results.json'))
    ep = tm['epoch']; e_list = tr['epsilon']; dp = arm not in ('SYNONLY_NP', 'A_NP', 'C_NP')   # FU
    val_sel = tr['val_auprc'][ep]
    rc_val = tr.get('rc_selections', {}).get('auprc_gate', {}).get('val')
    row = {'backbone': 'swin_t', 'eps_target': str(eps), 'arm_code': arm, 'arm': NAME[arm], 'lr': lr, 'seed': s,
           'selected_epoch_1based': ep + 1, 'val_auprc_benign_selected': round(val_sel, 6),
           'eps_at_selected_checkpoint': round(e_list[ep], 4) if dp else 'n/a (no DP)', 'eps_full_run': round(e_list[-1], 4) if dp else 'n/a (no DP)'}
    sb = stored(bj); sf = stored(fj) if fj else None
    pb = {ds: load_swin_preds(bd, ds) for ds, _ in DSN}; P[k + ('best',)] = pb
    pf = None
    if fd is not None:
        pf = {ds: load_swin_preds(fd, ds) for ds, _ in DSN}; P[k + ('final',)] = pf
    worst = 0.0; worst_ben = 0.0; sat = 0
    for ds, _ in DSN:
        for m in MET:
            row[f'{ds}_{m}'] = round(sb[ds][m], 6)
            row[f'{ds}_{m}_final_epoch'] = round(sf[ds][m], 6) if sf else 'n/a'
        for pp, src in ((pb, sb), (pf, sf)):
            if pp is None:
                continue
            ks = sorted(pp[ds]); mm = metrics([pp[ds][x][0] for x in ks], [pp[ds][x][1] for x in ks])
            worst = max(worst, abs(mm['auroc'] - src[ds]['auroc']), abs(mm['auprc_mal'] - src[ds]['auprc_mal']))
            worst_ben = max(worst_ben, abs(mm['auprc_ben'] - src[ds]['auprc_ben'])); sat += sum(pp[ds][x][1] in (0.0, 1.0) for x in ks)
    row['VERIFY_auroc_auprcmal_max_abs_diff'] = f'{worst:.1e}'
    row['VERIFY_auprcben_max_abs_diff_1minus_p_vs_evaluator'] = f'{worst_ben:.1e}'
    row['n_test_predictions_exactly_0_or_1'] = sat
    row['note_auprc_ben'] = ('reported = evaluator value (benign softmax column); 1 - p_malignant recomputation loses resolution near saturation'
                             if worst_ben > 1e-4 else '')
    row['source'] = prov; row['final_epoch_available'] = fd is not None
    # ---- config validation / acceptance
    txt = '\n'.join(p.read_text(errors='ignore') for p in logs_of(bd))
    m_tp = re.findall(r'Trainable parameters: ([\d,]+)', txt); m_lr = re.findall(r'Learning rates: backbone=([\d.e-]+), head=([\d.e-]+)', txt)
    lr_logged = float(m_lr[-1][1]) if m_lr else None
    ovr = re.findall(r'\[rc\] lr_override: 1e-05 -> ([\d.e-]+)', txt)
    chk = {'lr_in_training_log_equals_requested': lr_logged is not None and abs(lr_logged - float(lr)) < 1e-15,
           'lr_override_line_consistent': (float(ovr[-1]) == float(lr)) if lr != '1e-5' else (len(ovr) == 0),
           'trainable_params_296066': bool(m_tp) and m_tp[-1] == '296,066',
           'seed': tm.get('seed', s) == s if 'seed' in tm else True,
           'test_n_402_1106': sb['cbis_ddsm']['n'] == 402 and sb['bcdr']['n'] == 1106,
           'val_at_selected_equals_rc_selection': rc_val is None or abs(rc_val - val_sel) < 1e-12,
           'auroc_and_malignant_auprc_reproduce_from_predictions': worst < 1e-4}
    c = {'arm_code': arm, 'eps_target': str(eps), 'lr': lr, 'seed': s, 'run': bd.name, 'lr_logged': lr_logged, 'source': prov}
    if dp:
        e = float(eps); N, q, spe, div = SCHED[arm]; sg = sig(arm, int(e)); steps = spe * 300
        ds_ = tr.get('rc_dp_setup')
        if ds_:
            chk.update({'N_train': ds_['n_train'] == N, 'sample_rate_q': abs(ds_['sample_rate'] - q) < 1e-12,
                        'noise_multiplier_sigma': ds_['noise_multiplier'] == sg, 'steps_per_epoch': ds_['steps_per_epoch'] == spe,
                        'clip_C_1.0': ds_['max_grad_norm'] == 1.0, 'divisor': ds_['expected_batch_size_used'] == div})
            a = tr['rc_args']; chk.update({'delta_1e-4': a['delta'] == 1e-4, 'eps_target_arg': a['epsilon'] == e})
            c.update({'N_train': ds_['n_train'], 'q': ds_['sample_rate'], 'sigma': ds_['noise_multiplier'], 'steps': ds_['steps_per_epoch'] * 300,
                      'C': ds_['max_grad_norm'], 'divisor': ds_['expected_batch_size_used']})
        else:
            c['dp_setup_note'] = 'pre-instrumentation accepted run: schedule validated in the evidence package CONFIG_VALIDATION (188/188) and here via recomputed eps'
        eps_re = rdp_eps(q, sg, steps)
        chk.update({'epochs_300': len(e_list) == 300, 'eps_full_le_target': e_list[-1] <= e + 1e-9,
                    f'eps_selected_in_[{0.75 * e:g},{1.05 * e:g}]': 0.75 * e <= e_list[ep] <= 1.05 * e,
                    'eps_recomputed_rdp_equals_logged_full_run': abs(eps_re - e_list[-1]) < 1e-6 * max(1, e)})
        c.update({'eps_full_logged': e_list[-1], 'eps_full_recomputed_rdp': eps_re, 'eps_selected': e_list[ep]})
    else:
        a = tr.get('rc_args') or {}
        chk.update({'no_dp_flag_absent_enable_dp': '--enable_dp' not in json.dumps(json.load(open(bd / 'job.json'))) if (bd / 'job.json').exists() else True})
        c['dp_setup_note'] = 'non-private run (no DP-SGD); eps not applicable'
    if arm == 'SYNPRE_DPFT' and lr != '1e-5':
        pc = tr['rc_args'].get('pretrained_checkpoint') or ''
        chk['init_from_same_seed_same_lr_SynOnlyNP'] = pc.endswith(f'SynOnlyNP_epsnone_lr{lr}_seed{s}/best_model.pth')
    for kk, v in chk.items():
        c[f'CHECK_{kk}'] = v
    c['ACCEPTED'] = all(chk.values()); CFG.append(c)
    ROWS[k] = row
    return row


def contrast(block, label, pick, seeds, ck, x, y, eps, out):
    ka = [(x, str(eps), pick[x], s, ck) for s in seeds]; kb = [(y, str(eps), pick[y], s, ck) for s in seeds]
    if not all(k in P for k in ka + kb):
        out.append({'block': block, 'eps_target': str(eps), 'lr_setting': label, 'lrs_used': f'{NAME[x]}={pick[x]}, {NAME[y]}={pick[y]}',
                    'seeds': f'{seeds[0]}-{seeds[-1]}', 'checkpoint': ck, 'contrast': f'{NAME[x]} - {NAME[y]}', 'dataset': 'both', 'metric': 'all',
                    'note': 'not computed: final-epoch head not stored for an accepted run'}); return
    n = len(seeds); tc = st.t.ppf(0.975, n - 1)
    for ds, dn in DSN:
        keys = sorted(P[ka[0]][ds]); a1 = [P[k][ds] for k in ka]; a2 = [P[k][ds] for k in kb]
        assert all(sorted(p) == keys for p in a1 + a2)
        bp = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=True)
        bi = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=False) if ds == 'bcdr' else None
        sfx = '' if ck == 'best' else '_final_epoch'
        for m in MET:
            d = np.array([ROWS[(x, str(eps), pick[x], s)][f'{ds}_{m}{sfx}'] - ROWS[(y, str(eps), pick[y], s)][f'{ds}_{m}{sfx}'] for s in seeds])
            mu, sd = d.mean(), d.std(ddof=1)
            out.append({'block': block, 'eps_target': str(eps), 'lr_setting': label, 'lrs_used': f'{NAME[x]}={pick[x]}, {NAME[y]}={pick[y]}',
                        'seeds': f'{seeds[0]}-{seeds[-1]} (n={n})', 'checkpoint': ck, 'contrast': f'{NAME[x]} - {NAME[y]}', 'dataset': dn, 'metric': m,
                        'per_seed': ' / '.join(f'{v:+.4f}' for v in d), 'mean': round(mu, 4), 'sd_ddof1': round(sd, 4),
                        'n_seeds_positive': f'{int((d > 0).sum())}/{n}',
                        'SEED_T95': f'[{mu - tc * sd / np.sqrt(n):+.4f}, {mu + tc * sd / np.sqrt(n):+.4f}]',
                        'TEST_BOOT95_IMAGE': f'[{bi[m][1]:+.4f}, {bi[m][2]:+.4f}]' if bi else 'n/a (CBIS: patient bootstrap only)',
                        'TEST_BOOT95_PATIENT': f'[{bp[m][1]:+.4f}, {bp[m][2]:+.4f}]' + (' (reconstructed patients)' if ds == 'bcdr' else ' (patient IDs)'),
                        'note': ''})


def best_lr(arms, eps, lrs_by_arm, seeds=(42, 43, 44)):
    val = {(a, lr): float(np.mean([ROWS[(a, str(eps), lr, s)]['val_auprc_benign_selected'] for s in seeds])) for a in arms for lr in lrs_by_arm[a]}
    order = ['1e-5', '1e-4', '1e-3', '1e-2']
    best = {a: max(lrs_by_arm[a], key=lambda lr: (val[(a, lr)], -float(lr))) for a in arms}
    return {'backbone': 'swin_t', 'eps': str(eps), 'seeds_used_for_selection': list(seeds),
            'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
            'candidates': {NAME[a]: lrs_by_arm[a] for a in arms},
            'val_means': {f'{NAME[a]}@{lr}': round(v, 4) for (a, lr), v in val.items()},
            'best_lr': {NAME[a]: best[a] for a in arms},
            'best_at_top_of_grid': {NAME[a]: best[a] == max(lrs_by_arm[a], key=lambda l: order.index(l)) for a in arms}}, best


def main(export):
    S3 = (42, 43, 44); S7 = tuple(range(45, 52)); S10 = S3 + S7
    con, bests = [], {}
    # ---------- P2 / P2b: eps 1
    L1 = {'A': ['1e-5', '1e-4', '1e-3'], 'C': ['1e-5', '1e-4', '1e-3'], 'M1': ['1e-5', '1e-4', '1e-3']}
    for a, lrs in L1.items():
        for lr in lrs:
            for s in S3:
                register(a, 1, lr, s)
    bj, b = best_lr(('A', 'C', 'M1'), 1, L1); bests['swin_eps1'] = bj
    for label, pick in (('OWN_BEST_LR', b), ('COMMON_LR_1e-3', dict.fromkeys(L1, '1e-3')), ('COMMON_LR_1e-4', dict.fromkeys(L1, '1e-4')),
                        ('COMMON_LR_1e-5 (accepted protocol, reference)', dict.fromkeys(L1, '1e-5'))):
        for ck in ('best', 'final'):
            for x, y in (('C', 'A'), ('C', 'M1'), ('M1', 'A')):
                contrast('P2/P2b', label, pick, S3, ck, x, y, 1, con)
    # ---------- P2: eps 60
    L60 = {'A': ['1e-5', '1e-4', '1e-3', '1e-2'], 'C': ['1e-5', '1e-4', '1e-3', '1e-2']}
    for a, lrs in L60.items():
        for lr in lrs:
            for s in S3:
                register(a, 60, lr, s)
    bj, b = best_lr(('A', 'C'), 60, L60); bests['swin_eps60'] = bj
    for label, pick in (('OWN_BEST_LR', b), ('COMMON_LR_1e-3', dict.fromkeys(L60, '1e-3')), ('COMMON_LR_1e-2', dict.fromkeys(L60, '1e-2')),
                        ('COMMON_LR_1e-4', dict.fromkeys(L60, '1e-4')), ('COMMON_LR_1e-5 (accepted protocol, reference)', dict.fromkeys(L60, '1e-5'))):
        for ck in ('best', 'final'):
            contrast('P2', label, pick, S3, ck, 'C', 'A', 60, con)
    # ---------- eps 6: lr selection on seeds 42-44 (Task 1 + accepted), P3 10 seeds at fixed lr 1e-3, P5 at 1e-5
    L6 = {a: ['1e-5', '1e-4', '1e-3', '1e-2'] for a in ('A', 'C', 'M1', 'CPERM')}
    for a, lrs in L6.items():
        for lr in lrs:
            for s in S3:
                register(a, 6, lr, s)
        for s in S7:
            register(a, 6, '1e-3', s); register(a, 6, '1e-5', s)
    bj, b6 = best_lr(tuple(L6), 6, L6); bests['swin_eps6'] = bj
    C4 = (('C', 'A'), ('C', 'M1'), ('C', 'CPERM'), ('A', 'CPERM'))
    for label, pick, seeds, blk in (
            ('OWN_BEST_LR (= lr 1e-3, fixed in advance from seeds 42-44)', b6, S10, 'P3'),
            ('COMMON_LR_1e-3', dict.fromkeys(L6, '1e-3'), S10, 'P3'),
            ('COMMON_LR_1e-3 (new seeds 45-51 only)', dict.fromkeys(L6, '1e-3'), S7, 'P3'),
            ('COMMON_LR_1e-2 (Task 1, seeds 42-44)', dict.fromkeys(L6, '1e-2'), S3, 'P3'),
            ('COMMON_LR_1e-5 (accepted protocol, 10 seeds)', dict.fromkeys(L6, '1e-5'), S10, 'P5'),
            ('COMMON_LR_1e-5 (Task 6 seeds 45-51 only)', dict.fromkeys(L6, '1e-5'), S7, 'P5')):
        for ck in ('best', 'final'):
            for x, y in C4:
                contrast(blk, label, pick, seeds, ck, x, y, 6, con)
    # ---------- P4
    L4 = {'SYNONLY_DP': ['1e-5', '1e-3'], 'SYNONLY_NP': ['1e-5', '1e-3'], 'SYNPRE_DPFT': ['1e-5', '1e-3']}
    for a, lrs in L4.items():
        for lr in lrs:
            for s in S3:
                register(a, 'none' if a == 'SYNONLY_NP' else 6, lr, s)
    # best lr for P4 arms (SynOnlyNP rows are keyed eps 'none')
    val4 = {(a, lr): float(np.mean([ROWS[(a, 'none' if a == 'SYNONLY_NP' else '6', lr, s)]['val_auprc_benign_selected'] for s in S3]))
            for a in L4 for lr in L4[a]}
    b4 = {a: max(L4[a], key=lambda lr: (val4[(a, lr)], -float(lr))) for a in L4}
    bests['swin_eps6_P4'] = {'backbone': 'swin_t', 'eps': '6 (SynOnlyNP: no DP)', 'seeds_used_for_selection': list(S3),
                             'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
                             'candidates': {NAME[a]: L4[a] for a in L4}, 'val_means': {f'{NAME[a]}@{lr}': round(v, 4) for (a, lr), v in val4.items()},
                             'best_lr': {NAME[a]: b4[a] for a in L4},
                             'note': 'only lr 1e-5 (accepted) and 1e-3 (P4) were run for these arms; 1e-3 is the top of their grid. '
                                     'SynPreDPFT at lr X is initialised from the same-seed SynOnlyNP run at lr X (decision 1a).'}
    # P4 contrasts: cross-eps keys need a merged view -> alias SynOnlyNP under eps '6' for pairing (labelled non-private)
    for (a, e, lr, s), r in list(ROWS.items()):
        if a == 'SYNONLY_NP':
            ROWS[(a, '6', lr, s)] = r
            for ck in ('best', 'final'):
                if (a, e, lr, s, ck) in P:
                    P[(a, '6', lr, s, ck)] = P[(a, e, lr, s, ck)]
    pick_own = {**{a: b6[a] for a in ('A', 'C')}, **b4}
    for label, pick in (('OWN_BEST_LR', pick_own), ('COMMON_LR_1e-3', dict.fromkeys(['A', 'C', *L4], '1e-3')),
                        ('COMMON_LR_1e-5 (accepted protocol, reference)', dict.fromkeys(['A', 'C', *L4], '1e-5'))):
        for ck in ('best', 'final'):
            for x, y in (('SYNONLY_DP', 'C'), ('SYNONLY_DP', 'A'), ('SYNPRE_DPFT', 'A'), ('SYNPRE_DPFT', 'C'), ('SYNONLY_NP', 'A'), ('SYNONLY_NP', 'C')):
                contrast('P4', label, pick, S3, ck, x, y, 6, con)
    for k in [k for k in ROWS if k[0] == 'SYNONLY_NP' and k[1] == '6']:
        del ROWS[k]
    # ---------- write
    export.mkdir(parents=True, exist_ok=True)

    def dump(rr, name):
        f = []
        for r in rr:
            f += [k for k in r if k not in f]
        with open(export / name, 'w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=f); w.writeheader(); w.writerows(rr)
    rows = sorted(ROWS.values(), key=lambda r: (r['eps_target'], r['arm_code'], float(r['lr']), r['seed']))
    dump(rows, 'SWIN_PER_RUN.csv'); dump(CFG, 'SWIN_CONFIG_VALIDATION.csv'); dump(con, 'SWIN_CONTRASTS.csv')
    json.dump(bests, open(export / 'SWIN_BEST_LR.json', 'w'), indent=1)
    return rows, con, bests


if __name__ == '__main__':
    rows, con, bests = main(Path(sys.argv[1]))
    print('runs', len(rows), 'accepted', sum(c['ACCEPTED'] for c in CFG), '/', len(CFG))
    for c in CFG:
        if not c['ACCEPTED']:
            print('NOT ACCEPTED', c['run'], c['lr'], [k for k, v in c.items() if k.startswith('CHECK_') and v is False])
    for k, v in bests.items():
        print(k, json.dumps(v['best_lr']), json.dumps(v['val_means']))
    for c in con:
        if c.get('metric') == 'auroc' and c['checkpoint'] == 'best':
            print(f"{c['block']:6s} e{c['eps_target']:3s} {c['lr_setting'][:40]:40s} {c['contrast'][:44]:44s} {c['dataset']:9s} {c['mean']:+.4f} {c['n_seeds_positive']:5s} t{c['SEED_T95']} img{c['TEST_BOOT95_IMAGE'][:18]} pat{c['TEST_BOOT95_PATIENT'][:18]}")
