#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: e15fd7f55689a235f25d8222b8841b26fff8a3df32b75da4e100ee3460aca99f
"""eps-1 + no-DP follow-up analysis (CPU, read-only). Usage: analyze_eps1_followup.py <export_root> [A] [B] [C]
Writes LANE_A_SWIN_EPS1/, LANE_B_DINOV3_EPS1/, LANE_C_SWIN_NODP/, LANE_D_DINOV3_EPS60/ under <export_root>.
Swin-T lanes reuse analyze_core_swin.py (= the validated lr-extension analysis, copied, with no-DP arms added; changes marked FU).

Rules (user spec 2026-11-13):
  * best lr per arm = highest seed-mean VALIDATION benign AUPRC at the selected checkpoint, seeds 42-44, over every lr run for that
    arm; no test metric is used. A best lr at the edge of its grid is flagged.
  * contrasts at OWN_BEST_LR and COMMON_LR_1e-3, separately labelled; Lane A for seeds 42-51 and 45-51 alone; selected checkpoint and
    final epoch; AUROC, malignant AUPRC (and benign AUPRC); SEED_T95 (df n-1), TEST_BOOT95_IMAGE (BCDR), TEST_BOOT95_PATIENT;
    B = 1000, seed 20261109. A contrast uses only seeds where both arms have runs at the used lr; the seeds are stated per row.
"""
import json, sys, csv
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '$MDP_RESULTS/paper_final/lr_tuning_extension/scripts')
import analyze_core_swin as M
from rc_stats_fast import metrics, paired_bootstrap_all, MET
from opacus.accountants.utils import get_noise_multiplier

FU = Path('$MDP_RESULTS/paper_final/eps1_followup'); FR = FU / 'swin_runs'
_orig_locate = M.locate
S3, S7 = (42, 43, 44), tuple(range(45, 52)); S10 = S3 + S7
ORDER = ['1e-5', '1e-4', '1e-3', '1e-2']


def locate(arm, eps, lr, s):
    n = M.NEWNAME[arm]; d = FR / f'{n}_eps{eps}_lr{lr}_seed{s}'
    if (d / 'test_metrics_final.json').exists():
        gate = (d / 'GATE_REPRODUCTION_CHECK.json').exists()
        return d, d / 'test_metrics.json', d / 'final_epoch', d / 'test_metrics_final.json', 'follow-up run' + (' (gate rerun; bit-identical to the accepted run)' if gate else '')
    return _orig_locate(arm, eps, lr, s)


M.locate = locate


def exists(arm, eps, lr, s):
    try:
        bd, bj, *_ = locate(arm, eps, lr, s); return Path(bj).exists() and (Path(bd) / 'training_results.json').exists()
    except (FileNotFoundError, KeyError):
        return False


def dump(rr, path):
    f = []
    for r in rr:
        f += [k for k in r if k not in f]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=f); w.writeheader(); w.writerows(rr)


def val_table(rows_by_key, cand, eps, name):
    out = []
    for a, lrs in cand.items():
        r = {'arm': name[a]}
        for lr in ORDER:
            v = [rows_by_key[(a, eps, lr, s)]['val_auprc_benign_selected'] for s in S3 if (a, eps, lr, s) in rows_by_key]
            r[f'lr_{lr}'] = round(float(np.mean(v)), 4) if len(v) == 3 else 'not run'
        out.append(r)
    return out


def best_and_edge(val, cand):
    best = {a: max(cand[a], key=lambda lr: (val[(a, lr)], -float(lr))) for a in cand}
    edge = {a: best[a] in (min(cand[a], key=ORDER.index), max(cand[a], key=ORDER.index)) for a in cand}
    return best, edge


def swin_contrasts(label_sets, pairs, eps, seed_sets, block):
    con = []
    have = lambda a, lr: tuple(s for s in S10 if (a, str(eps), lr, s) in M.ROWS)
    for label, pick in label_sets:
        for x, y in pairs:
            common = [s for s in have(x, pick[x]) if s in have(y, pick[y])]
            for tag, pool in seed_sets:
                ss = tuple(s for s in common if s in pool)
                if len(ss) < 2:
                    con.append({'block': block, 'eps_target': str(eps), 'lr_setting': label, 'lrs_used': f'{M.NAME[x]}={pick[x]}, {M.NAME[y]}={pick[y]}',
                                'seed_set': tag, 'contrast': f'{M.NAME[x]} - {M.NAME[y]}',
                                'note': f'not computed: fewer than 2 seeds with both arms run at these lrs ({list(ss)})'})
                    continue
                for ck in ('best', 'final'):
                    n0 = len(con); M.contrast(block, label, pick, ss, ck, x, y, eps, con)
                    for r in con[n0:]:
                        r['seed_set'] = tag if len(ss) == len(pool) else f'{tag}: only {len(ss)} of {len(pool)} seeds have both arms at these lrs'
    return con


# ------------------------------------------------------------------ Lane A
def lane_a(ex):
    CAND = {a: list(ORDER) for a in ('A', 'M1', 'C', 'CPERM')}
    for a, lrs in CAND.items():
        for lr in lrs:
            for s in S10:
                if exists(a, 1, lr, s):
                    M.register(a, 1, lr, s)
    val = {(a, lr): float(np.mean([M.ROWS[(a, '1', lr, s)]['val_auprc_benign_selected'] for s in S3])) for a in CAND for lr in CAND[a]}
    best, edge = best_and_edge(val, CAND)
    dec = {}
    for f in ('DECISION_A1_best_lr.json', 'DECISION_A3_shuffled_best_lr.json'):
        p = FU / 'launcher' / f
        if p.exists():
            dec[f] = json.load(open(p))
    cons = ({M.NEWNAME[a]: best[a] for a in ('A', 'M1', 'C')} == dec.get('DECISION_A1_best_lr.json', {}).get('best_lr')) and \
           (dec.get('DECISION_A3_shuffled_best_lr.json', {}).get('best_lr', {}).get('MixedShuffled') == best['CPERM'])
    bj = {'backbone': 'swin_t', 'eps': 1, 'seeds_used_for_selection': list(S3), 'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
          'candidates': {M.NAME[a]: CAND[a] for a in CAND}, 'val_means': {f'{M.NAME[a]}@{lr}': round(v, 4) for (a, lr), v in val.items()},
          'best_lr': {M.NAME[a]: best[a] for a in CAND}, 'best_at_grid_edge': {M.NAME[a]: edge[a] for a in CAND},
          'launcher_decisions_match_this_selection': cons, 'launcher_decisions': dec}
    con = swin_contrasts((('OWN_BEST_LR', best), ('COMMON_LR_1e-3', dict.fromkeys(CAND, '1e-3'))),
                         (('C', 'A'), ('C', 'M1'), ('M1', 'A'), ('C', 'CPERM'), ('A', 'CPERM')), 1,
                         (('seeds 42-51', S10), ('seeds 45-51 only', S7)), 'LANE_A')
    rows = [r for k, r in M.ROWS.items() if k[1] == '1']
    cfg = [c for c in M.CFG if c['eps_target'] == '1']
    d = ex / 'LANE_A_SWIN_EPS1'
    dump(sorted(rows, key=lambda r: (r['arm_code'], float(r['lr']), r['seed'])), d / 'PER_RUN.csv'); dump(cfg, d / 'CONFIG_VALIDATION.csv')
    dump(con, d / 'CONTRASTS.csv'); dump(val_table(M.ROWS, {a: CAND[a] for a in CAND}, '1', M.NAME), d / 'VALIDATION_BY_ARM_AND_LR.csv')
    json.dump(bj, open(d / 'BEST_LR.json', 'w'), indent=1)
    return rows, cfg, con, bj


# ------------------------------------------------------------------ Lane C
def lane_c(ex):
    CAND = {'A_NP': list(ORDER), 'C_NP': list(ORDER)}
    for a in CAND:
        for lr in ORDER:
            for s in S3:
                M.register(a, 'none', lr, s)
    for a in ('A', 'C'):                        # DP eps 6 comparators (Task 1 + accepted runs), own best lr from validation
        for lr in ORDER:
            for s in S3:
                M.register(a, 6, lr, s)
    val = {(a, lr): float(np.mean([M.ROWS[(a, 'none', lr, s)]['val_auprc_benign_selected'] for s in S3])) for a in CAND for lr in ORDER}
    best, edge = best_and_edge(val, CAND)
    v6 = {(a, lr): float(np.mean([M.ROWS[(a, '6', lr, s)]['val_auprc_benign_selected'] for s in S3])) for a in ('A', 'C') for lr in ORDER}
    b6, e6 = best_and_edge(v6, {'A': ORDER, 'C': ORDER})
    bj = {'backbone': 'swin_t', 'eps': 'none (no classifier DP)', 'seeds_used_for_selection': list(S3),
          'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint (no eps window); test metrics not used',
          'candidates': {M.NAME[a]: CAND[a] for a in CAND}, 'val_means': {f'{M.NAME[a]}@{lr}': round(v, 4) for (a, lr), v in val.items()},
          'best_lr': {M.NAME[a]: best[a] for a in CAND}, 'best_at_grid_edge': {M.NAME[a]: edge[a] for a in CAND},
          'dp_eps6_comparators': {'val_means': {f'{M.NAME[a]} eps6@{lr}': round(v, 4) for (a, lr), v in v6.items()},
                                  'best_lr': {M.NAME[a]: b6[a] for a in ('A', 'C')}}}
    con = swin_contrasts((('OWN_BEST_LR', best), ('COMMON_LR_1e-3', dict.fromkeys(CAND, '1e-3')),
                          ('COMMON_LR_1e-5 (accepted no-DP protocol, reference)', dict.fromkeys(CAND, '1e-5'))),
                         (('C_NP', 'A_NP'),), 'none', (('seeds 42-44', S3),), 'LANE_C')
    # DP cost at the tuned rate: alias eps-6 rows under eps 'none' with arm codes A6 / C6 (labelled), own best lr each
    for (a, e, lr, s), r in list(M.ROWS.items()):
        if e == '6' and a in ('A', 'C'):
            M.ROWS[(a + '6', 'none', lr, s)] = r
            for ck in ('best', 'final'):
                if (a, e, lr, s, ck) in M.P:
                    M.P[(a + '6', 'none', lr, s, ck)] = M.P[(a, e, lr, s, ck)]
    pick = {'A_NP': best['A_NP'], 'C_NP': best['C_NP'], 'A6': b6['A'], 'C6': b6['C']}
    dpc = swin_contrasts((('DP_COST_OWN_BEST_LR (no DP at its best lr - DP eps 6 at its best lr)', pick),),
                         (('A_NP', 'A6'), ('C_NP', 'C6')), 'none', (('seeds 42-44', S3),), 'LANE_C_DP_COST')
    for k in [k for k in M.ROWS if k[0] in ('A6', 'C6')]:
        del M.ROWS[k]
    rows = [r for k, r in M.ROWS.items() if k[1] == 'none' and k[0] in CAND]
    cfg = [c for c in M.CFG if c['arm_code'] in CAND]
    d = ex / 'LANE_C_SWIN_NODP'
    dump(sorted(rows, key=lambda r: (r['arm_code'], float(r['lr']), r['seed'])), d / 'PER_RUN.csv'); dump(cfg, d / 'CONFIG_VALIDATION.csv')
    dump(con + dpc, d / 'CONTRASTS.csv'); dump(val_table(M.ROWS, CAND, 'none', M.NAME), d / 'VALIDATION_BY_ARM_AND_LR.csv')
    json.dump(bj, open(d / 'BEST_LR.json', 'w'), indent=1)
    return rows, cfg, con + dpc, bj


# ------------------------------------------------------------------ Lanes B and D (DINOv3)
DST = Path('$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/runs')
FEAT_SHA = '91bb1eb8821aecccd5301dec3fd31a248154dc064c90f96aa8758cc954029e34'
DN = {'A': 'Real', 'M1': 'Real, matched schedule', 'C': 'Mixed'}
DEXP = {'A': (1104, 1 / 9, 2700), 'M1': (1104, 1 / 33, 9900), 'C': (4104, 1 / 33, 9900)}
DSK = (('cbis_ddsm', 'cbis_test', 'CBIS-DDSM'), ('bcdr', 'bcdr_test', 'BCDR'))
DRUNS = {1: FU / 'dinov3_runs', 60: FU / 'dinov3_eps60_runs'}


def dino_dir(arm, eps, lr, s):
    if lr == '1e-5' and arm in ('A', 'C'):
        return DST / f"DINOV3_{'real' if arm == 'A' else 'realsyn'}_vits16_mlp_head_dp_eps{eps}_seed{s}", f'accepted DINOv3 eps-{eps} run'
    n = {'A': 'real', 'C': 'realsyn', 'M1': 'M1_real_bs34'}[arm]
    return DRUNS[eps] / f'DINOV3_{n}_eps{eps}_lr{lr}_seed{s}', 'follow-up run'


def dino_preds(d, fname):
    key = {'bcdr_test': 'bcdr', 'cbis_test': 'cbis_ddsm'}; out = {'bcdr': {}, 'cbis_ddsm': {}}
    for r in csv.DictReader(open(Path(d) / fname)):
        out[key[r['dataset']]][r['relative_path']] = (int(r['gt_malignant']), float(r['p_malignant']))
    return out


def dino_lane(ex, eps, folder, block):
    """DINOv3 lane at eps: every (arm, lr, seed) run that exists for arms A / C (lr 1e-5..1e-2) and M1 (whatever lrs were run)."""
    rows, cfg, P = {}, [], {}
    cand = {a: [lr for lr in ORDER if all(dino_dir(a, eps, lr, s)[0].joinpath('test_metrics.json').exists() for s in S3)] for a in DN}
    cand = {a: v for a, v in cand.items() if v}
    for arm, lrs in cand.items():
        for lr in lrs:
            for s in S3:
                d, prov = dino_dir(arm, eps, lr, s)
                tm = json.load(open(d / 'test_metrics.json'))
                fexists = (d / 'final_test_metrics.json').exists() and (d / 'final_test_predictions.csv').exists()
                fm = json.load(open(d / 'final_test_metrics.json')) if fexists else None
                P[(arm, lr, s, 'best')] = dino_preds(d, 'test_predictions.csv')
                if fexists:
                    P[(arm, lr, s, 'final')] = dino_preds(d, 'final_test_predictions.csv')
                row = {'backbone': 'dinov3_vits16', 'eps_target': str(eps), 'arm_code': arm, 'arm': DN[arm], 'lr': lr, 'seed': s,
                       'selected_epoch_1based': tm['selected_epoch_0based'] + 1, 'val_auprc_benign_selected': round(tm['val_auprc_benign_selected'], 6),
                       'eps_at_selected_checkpoint': round(tm['epsilon_selected'], 4), 'eps_full_run': round(tm['epsilon_full_run'], 4)}
                worst = 0.0
                for ds, k, _ in DSK:
                    for m, mk in (('auroc', 'auroc'), ('auprc_mal', 'auprc_malignant'), ('auprc_ben', 'auprc_benign')):
                        row[f'{ds}_{m}'] = round(tm['test'][k][mk], 6)
                        row[f'{ds}_{m}_final_epoch'] = round(fm['test'][k][mk], 6) if fm else 'n/a'
                    for ck, src in (('best', tm), ('final', fm)):
                        if (arm, lr, s, ck) not in P:
                            continue
                        pp = P[(arm, lr, s, ck)][ds]; ks = sorted(pp); mm = metrics([pp[x][0] for x in ks], [pp[x][1] for x in ks])
                        worst = max(worst, abs(mm['auroc'] - src['test'][k]['auroc']), abs(mm['auprc_mal'] - src['test'][k]['auprc_malignant']))
                row['VERIFY_auroc_auprcmal_max_abs_diff'] = f'{worst:.1e}'
                row['note_auprc_ben'] = 'reported = trainer value (benign-probability column)'
                row['source'] = prov; row['final_epoch_available'] = fexists
                rows[(arm, lr, s)] = row
                N, q, steps = DEXP[arm]; a = tm.get('args', {})
                sig_exp = get_noise_multiplier(target_epsilon=float(eps), target_delta=1e-4, sample_rate=q, epochs=300, accountant='rdp')
                lr_rec = a.get('lr', 1e-5 if lr == '1e-5' else None)
                chk = {'N_train': tm['N_train'] == N, 'sample_rate_q': abs(tm['sample_rate'] - q) < 1e-12,
                       'sigma_equals_opacus_calibration': abs(tm['sigma'] - sig_exp) < 1e-12, 'optimizer_steps': tm['optimizer_steps'] == steps,
                       'clip_C_1.0': tm['max_grad_norm'] == 1.0, 'delta_1e-4': tm['delta'] == 1e-4, 'accountant_rdp': tm['accountant'] == 'rdp',
                       f'eps_full_le_{eps}': tm['epsilon_full_run'] <= eps + 1e-9,
                       f'eps_selected_in_[{0.75 * eps:g},{1.05 * eps:g}]': 0.75 * eps <= tm['epsilon_selected'] <= 1.05 * eps,
                       'lr_recorded_equals_requested': lr_rec is not None and abs(lr_rec - float(lr)) < 1e-15, 'seed': tm['seed'] == s,
                       'head_params_74306': tm['head_trainable_params'] == 74306, 'features_sha256': tm['features_sha256'] == FEAT_SHA,
                       'test_n_402_1106': tm['test']['cbis_test']['n'] == 402 and tm['test']['bcdr_test']['n'] == 1106,
                       'auroc_and_malignant_auprc_reproduce_from_predictions': worst < 1e-9}
                cfg.append({'arm_code': arm, 'lr': lr, 'seed': s, 'run': d.name, 'N_train': tm['N_train'], 'q': tm['sample_rate'], 'sigma': tm['sigma'],
                            'sigma_expected': sig_exp, 'steps': tm['optimizer_steps'], 'eps_full': tm['epsilon_full_run'], 'eps_selected': tm['epsilon_selected'],
                            'lr_recorded': lr_rec, **{f'CHECK_{k}': v for k, v in chk.items()}, 'ACCEPTED': all(chk.values())})
    val = {(a, lr): float(np.mean([rows[(a, lr, s)]['val_auprc_benign_selected'] for s in S3])) for a in cand for lr in cand[a]}
    best, edge = best_and_edge(val, cand)
    bj = {'backbone': 'dinov3_vits16', 'eps': eps, 'seeds_used_for_selection': list(S3),
          'rule': 'highest seed-mean validation benign AUPRC at the selected checkpoint; test metrics not used',
          'candidates': {DN[a]: cand[a] for a in cand}, 'val_means': {f'{DN[a]}@{lr}': round(v, 4) for (a, lr), v in val.items()},
          'best_lr': {DN[a]: best[a] for a in cand}, 'best_at_grid_edge': {DN[a]: edge[a] for a in cand}}
    if 'M1' in cand and len(cand['M1']) < len(ORDER):
        bj['note_matched'] = f'Real matched schedule run only at {cand["M1"]} (conditional rule); its "best lr" is among those only, so its edge flag is not meaningful.'
    con = []; tc = st.t.ppf(0.975, 2)
    pairs = [('C', 'A')] + ([('C', 'M1'), ('M1', 'A')] if 'M1' in cand else [])
    for label, pick in (('OWN_BEST_LR', best), ('COMMON_LR_1e-3', {a: '1e-3' for a in cand})):
        for ck in ('best', 'final'):
            for x, y in pairs:
                ka = [(x, pick[x], s, ck) for s in S3]; kb = [(y, pick[y], s, ck) for s in S3]
                base = {'block': block, 'eps_target': str(eps), 'lr_setting': label, 'lrs_used': f'{DN[x]}={pick[x]}, {DN[y]}={pick[y]}',
                        'seed_set': 'seeds 42-44', 'checkpoint': ck, 'contrast': f'{DN[x]} - {DN[y]}'}
                if pick[x] not in cand[x] or pick[y] not in cand[y]:
                    con.append({**base, 'note': 'not computed: an arm was not run at this lr'}); continue
                if not all(k in P for k in ka + kb):
                    con.append({**base, 'note': 'not computed: final-epoch predictions not stored for an accepted run'}); continue
                for ds, k, dn in DSK:
                    keys = sorted(P[ka[0]][ds]); a1 = [P[q][ds] for q in ka]; a2 = [P[q][ds] for q in kb]
                    bp = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=True)
                    bi = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=False) if ds == 'bcdr' else None
                    sfx = '' if ck == 'best' else '_final_epoch'
                    for m in MET:
                        dd = np.array([rows[(x, pick[x], s)][f'{ds}_{m}{sfx}'] - rows[(y, pick[y], s)][f'{ds}_{m}{sfx}'] for s in S3]); mu, sd = dd.mean(), dd.std(ddof=1)
                        con.append({**base, 'dataset': dn, 'metric': m, 'per_seed': ' / '.join(f'{v:+.4f}' for v in dd), 'mean': round(mu, 4), 'sd_ddof1': round(sd, 4),
                                    'n_seeds_positive': f'{int((dd > 0).sum())}/3', 'SEED_T95': f'[{mu - tc * sd / np.sqrt(3):+.4f}, {mu + tc * sd / np.sqrt(3):+.4f}]',
                                    'TEST_BOOT95_IMAGE': f'[{bi[m][1]:+.4f}, {bi[m][2]:+.4f}]' if bi else 'n/a (CBIS: patient bootstrap only)',
                                    'TEST_BOOT95_PATIENT': f'[{bp[m][1]:+.4f}, {bp[m][2]:+.4f}]' + (' (reconstructed patients)' if ds == 'bcdr' else ' (patient IDs)'), 'note': ''})
    d = ex / folder
    dump(list(rows.values()), d / 'PER_RUN.csv'); dump(cfg, d / 'CONFIG_VALIDATION.csv'); dump(con, d / 'CONTRASTS.csv')
    dump(val_table({(a, str(eps), lr, s): r for (a, lr, s), r in rows.items()}, cand, str(eps), DN), d / 'VALIDATION_BY_ARM_AND_LR.csv')
    json.dump(bj, open(d / 'BEST_LR.json', 'w'), indent=1)
    return list(rows.values()), cfg, con, bj


def lane_b(ex):
    return dino_lane(ex, 1, 'LANE_B_DINOV3_EPS1', 'LANE_B')


def lane_d(ex):
    return dino_lane(ex, 60, 'LANE_D_DINOV3_EPS60', 'LANE_D')


def show(name, res):
    rows, cfg, con, bj = res
    print(f'== {name}: runs {len(rows)} accepted {sum(c["ACCEPTED"] for c in cfg)}/{len(cfg)}')
    for c in cfg:
        if not c['ACCEPTED']:
            print('  NOT ACCEPTED', c['run'], [k for k, v in c.items() if k.startswith('CHECK_') and v is False])
    print('  best', json.dumps(bj['best_lr']), 'edge', json.dumps(bj['best_at_grid_edge']))
    print('  val', json.dumps(bj['val_means']))
    for c in con:
        if c.get('metric') in ('auroc', 'auprc_mal') and c.get('checkpoint') == 'best':
            print(f"  {c['lr_setting'][:28]:28s} {c['seed_set'][:22]:22s} {c['contrast'][:38]:38s} {c['dataset']:9s} {c['metric']:9s} {c['mean']:+.4f} {c['n_seeds_positive']:5s} t{c['SEED_T95']} img{c['TEST_BOOT95_IMAGE'][:18]} pat{c['TEST_BOOT95_PATIENT'][:18]}")
        elif str(c.get('note', '')).startswith('not computed'):
            print('  NOTE', c['lr_setting'][:30], c.get('seed_set'), c['contrast'], c.get('checkpoint', ''), c['note'][:90])


if __name__ == '__main__':
    ex = Path(sys.argv[1]); lanes = sys.argv[2:] or ['A', 'B', 'C', 'D']
    import datetime, getpass
    with open(FU / 'logs' / 'ANALYSIS_ACCESS_LOG.tsv', 'a') as h:   # item (3): when test metrics were first READ by any analysis
        h.write(f"{datetime.datetime.now().isoformat()}\tlanes={','.join(lanes)}\texport={ex}\treads test metrics of all registered runs of these lanes\n")
    if 'A' in lanes:
        show('LANE A', lane_a(ex))
    if 'C' in lanes:
        show('LANE C', lane_c(ex))
    if 'B' in lanes:
        show('LANE B', lane_b(ex))
    if 'D' in lanes:
        show('LANE D', lane_d(ex))
