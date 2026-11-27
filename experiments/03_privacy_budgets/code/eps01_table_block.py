#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 3dcb8d54b3ef091aa10a5febbe46c9af16e22dbc1e09ac6d429cd45dc9b76585
"""epsilon=0.1 analysis: per-seed metrics, summaries, paired contrasts, epsilon-1 vs epsilon-0.1 difference-in-differences,
Table-2 LaTeX block. Statistics reuse the accepted paired-routes implementation (rc_stats_fast.paired_bootstrap_all,
B=1000, rng 20261109, patient/group cluster bootstrap, same draws for all compared predictions, mean of seed-specific
differences; seed SD and Student-t intervals reported separately). Only runs whose LR was chosen by the locked
validation decision enter the main table; the LR=1e-3 rows are the requested 'reproduce the existing tuned LR'
sensitivity. Never reads test results to choose anything."""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '4'
import sys, json, csv
from pathlib import Path
import numpy as np
from scipy.stats import t
WS = Path('$MDP_WORKSPACE')
sys.path.insert(0, str(WS / 'analysis/midl_reviewer_controls_20261109/scripts'))
from rc_stats import load_swin_preds, load_dino_preds
from rc_stats_fast import metrics, paired_bootstrap_all
ROOT = WS / 'analysis/midl_supervisor_additions_20261120'
RUNS = Path('$MDP_RESULTS/midl_supervisor_additions_20261120/eps01_runs')
PROV = WS / 'analysis/ccnet_audit_paired_routes_20261116/PREDICTION_AND_CHECKPOINT_PROVENANCE.csv'
B, BSEED = 1000, 20261109
ROUTES = {'Real': 'Real-only', 'Mixed': 'Real+Syn', 'SynPre': 'SynPre+RealFT'}
DS = ['cbis_ddsm', 'bcdr']
T1 = WS / 'analysis/table1_completion_study_20261114'
SYNNP_INIT_DIRS = {  # same stage-1 heads the SynPre runs started from (eps01_study.SYNNP_INIT), directories only
    ('swin', 1e-5): '$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs/SYNONLY_NP_seed{s}',
    ('swin', 1e-3): '$MDP_RESULTS/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{s}',
    ('dino', 1e-5): '$MDP_RESULTS/paper_final/task5_dinov3_missing_arms/runs/DINOV3_SYNONLY_NP_seed{s}',
    ('dino', 1e-3): str(T1) + '/runs/dino_SynNP_epsnone_lr0.001_seed{s}'}


def load(d, bb, ds): return (load_dino_preds if bb == 'dino' else load_swin_preds)(Path(d), ds)


def write(name, rows):
    with open(ROOT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def decisions(bb):
    lock = ROOT / 'decisions' / f'{bb}_ALL_DECISIONS_LOCKED.json'
    if not lock.exists(): return None
    return {r: json.load(open(ROOT / 'decisions' / f'{bb}_{r}_eps0.1.json')) for r in ROUTES}


def run_dir(bb, route, lr, s): return RUNS / f'{bb}_{route}_eps0.1_lr{lr:g}_seed{s}'


def acct(d):
    p = Path(d) / 'ACCOUNTING_AND_CONFIG_CHECK.json'
    return json.load(open(p)) if p.exists() else None


def eps1_dirs():
    out = {}
    for r in csv.DictReader(open(PROV)):
        if r['role'] == 'test_metrics.json':
            route = {'Real-only': 'Real', 'Augmentation': 'Mixed', 'SynPre+RealFT': 'SynPre'}[r['route']]
            out[(r['backbone'], int(r['epsilon']), route, int(r['seed']))] = str(Path(r['path']).parent)
    return out


def main():
    per, summ, con, did, inv, tex_rows = [], [], [], [], [], []
    E1 = eps1_dirs(); preds = {}
    for bb in ['swin', 'dino']:
        dec = decisions(bb)
        if dec is None: print(bb, 'decisions not locked yet'); continue
        configs = []   # (label, route, lr, seeds, role)
        for route in ROUTES:
            lr = dec[route]['selected_lr']
            if lr is None: continue
            seeds = [s for s in range(42, 52) if (run_dir(bb, route, lr, s) / 'EVAL_COMPLETE.json').exists()]
            configs.append(('selected', route, lr, seeds))
            if lr != 1e-3:
                s3 = [s for s in (42, 43, 44) if (run_dir(bb, route, 1e-3, s) / 'EVAL_COMPLETE.json').exists()]
                configs.append(('lr1e-3_sensitivity', route, 1e-3, s3))
        for role, route, lr, seeds in configs:
            for s in seeds:
                d = run_dir(bb, route, lr, s); a = acct(d)
                inv.append({'backbone': bb, 'route': ROUTES[route], 'role': role, 'lr': lr, 'seed': s, 'run_dir': str(d),
                            'selected_epoch_0based': a['selected_epoch_0based'], 'val_benign_auprc_selected': a['selected_validation_benign_auprc'],
                            'sigma': a['sigma'], 'q': a['q'], 'optimizer_updates': a['actual_optimizer_updates'],
                            'epsilon_full_run': a['epsilon_full_recomputed'], 'epsilon_selected_checkpoint': a['epsilon_selected_recomputed'],
                            'delta': a['delta'], 'accounting_checks_pass': a['ALL_ACCOUNTING_CHECKS_PASS']})
                for ds in DS:
                    p = load(d, bb, ds); keys = sorted(p); mm = metrics([p[k][0] for k in keys], [p[k][1] for k in keys])
                    preds[(bb, role, route, s, ds)] = p
                    per.append({'backbone': bb, 'epsilon': 0.1, 'route': ROUTES[route], 'role': role, 'lr': lr, 'seed': s, 'dataset': ds,
                                'auroc': mm['auroc'], 'auprc_malignant': mm['auprc_mal'], 'selected_epoch_0based': a['selected_epoch_0based'],
                                'epsilon_selected_checkpoint': a['epsilon_selected_recomputed'], 'run_dir': str(d)})
            for ds in DS:
                for subset, ss in (('seeds42-44', [s for s in seeds if s <= 44]), ('all_available', seeds)):
                    if subset == 'all_available' and len(ss) == len([s for s in seeds if s <= 44]): continue
                    rows = [r for r in per if r['backbone'] == bb and r['role'] == role and r['route'] == ROUTES[route] and r['dataset'] == ds and r['seed'] in ss]
                    if not rows: continue
                    au = np.array([r['auroc'] for r in rows]); ap = np.array([r['auprc_malignant'] for r in rows])
                    summ.append({'backbone': bb, 'epsilon': 0.1, 'delta': 1e-4, 'route': ROUTES[route], 'role': role, 'lr': lr, 'dataset': ds, 'seed_set': subset,
                                 'n': len(rows), 'seeds': ' '.join(str(r['seed']) for r in rows),
                                 'auroc_mean': au.mean(), 'auroc_sd_ddof1': au.std(ddof=1) if len(au) > 1 else np.nan,
                                 'auprc_mal_mean': ap.mean(), 'auprc_mal_sd_ddof1': ap.std(ddof=1) if len(ap) > 1 else np.nan,
                                 'n_seeds_auroc_le_0.55': int((au <= 0.55).sum())})
        # ---- synthetic-only reference (non-private head trained on CC-NET only; stage 1 of SynPre at the SynPre LR)
        lr_sp = dec['SynPre']['selected_lr']
        if lr_sp is not None:
            def synonly_dir(s):
                if s <= 44:
                    return Path(SYNNP_INIT_DIRS[(bb, lr_sp)].format(s=s))
                return RUNS.parent / 'synnp_ext' / f'{bb}_SynNP_lr{lr_sp:g}_seed{s}'
            for s in range(42, 52):
                d = synonly_dir(s)
                ok = (d / 'test_metrics.json').exists() if bb == 'dino' else (d / 'predictions_cbis_ddsm_test_metrics.csv').exists()
                if not ok: continue
                for ds in DS:
                    p = load(d, bb, ds); keys = sorted(p); mm = metrics([p[k][0] for k in keys], [p[k][1] for k in keys])
                    preds[(bb, 'selected', 'SynOnly', s, ds)] = p
                    per.append({'backbone': bb, 'epsilon': 'none (non-private; no real records)', 'route': 'Synthetic-only head', 'role': 'reference', 'lr': lr_sp,
                                'seed': s, 'dataset': ds, 'auroc': mm['auroc'], 'auprc_malignant': mm['auprc_mal'], 'run_dir': str(d)})
            for ds in DS:
                for subset in ('seeds42-44', 'all_available'):
                    rows = [r for r in per if r['backbone'] == bb and r['route'] == 'Synthetic-only head' and r['dataset'] == ds and (subset == 'all_available' or r['seed'] <= 44)]
                    if not rows or (subset == 'all_available' and all(r['seed'] <= 44 for r in rows)): continue
                    au = np.array([r['auroc'] for r in rows]); ap = np.array([r['auprc_malignant'] for r in rows])
                    summ.append({'backbone': bb, 'epsilon': 'none', 'route': 'Synthetic-only head', 'role': 'reference', 'lr': lr_sp, 'dataset': ds, 'seed_set': subset,
                                 'n': len(rows), 'seeds': ' '.join(str(r['seed']) for r in rows), 'auroc_mean': au.mean(), 'auroc_sd_ddof1': au.std(ddof=1),
                                 'auprc_mal_mean': ap.mean(), 'auprc_mal_sd_ddof1': ap.std(ddof=1)})
        # ---- paired contrasts at eps 0.1 (selected configs)
        def contrast(a_list, b_list, seeds, ds, label, extra):
            keys = sorted(a_list[0]); y = [a_list[0][k][0] for k in keys]
            for P in a_list + b_list: assert sorted(P) == keys and [P[k][0] for k in keys] == y
            boot = paired_bootstrap_all(keys, a_list, b_list, B=B, seed=BSEED, cluster=True)
            img = paired_bootstrap_all(keys, a_list, b_list, B=B, seed=BSEED, cluster=False) if ds == 'bcdr' else None
            out = []
            for m in ['auroc', 'auprc_mal']:
                return_m = boot[m]
                da = [metrics(y, [A[k][1] for k in keys])[m] - metrics(y, [Bp[k][1] for k in keys])[m] for A, Bp in zip(a_list, b_list)]
                dif = np.array(da)
                if extra.get('did_pairs'): dif = dif[:len(dif) // 2] + dif[len(dif) // 2:]   # (A01-R01) + (R1-A1) per seed
                scale = 2.0 if extra.get('did_pairs') else 1.0
                mean, lo, hi, n = (scale * return_m[0], scale * return_m[1], scale * return_m[2], return_m[3])
                assert abs(mean - dif.mean()) < 1e-9
                sd = dif.std(ddof=1) if len(dif) > 1 else np.nan; half = t.ppf(.975, len(dif) - 1) * sd / np.sqrt(len(dif)) if len(dif) > 1 else np.nan
                out.append({'backbone': bb, 'dataset': ds, 'contrast': label, 'metric': m, 'seeds': ' '.join(map(str, seeds)), 'n_seeds': len(seeds),
                            'difference': mean, 'group_bootstrap_ci95_lo': lo, 'group_bootstrap_ci95_hi': hi, 'valid_bootstrap': n,
                            'seed_sd_ddof1': sd, 'seed_t95_lo': mean - half, 'seed_t95_hi': mean + half, 'n_positive_seed_differences': int((dif > 0).sum()),
                            'per_seed_differences': json.dumps(dict(zip(map(str, seeds), np.round(dif, 6).tolist()))),
                            'bcdr_image_bootstrap_lo': (scale * img[m][1]) if img else '', 'bcdr_image_bootstrap_hi': (scale * img[m][2]) if img else '',
                            'bootstrap': f'rc_stats_fast.paired_bootstrap_all B={B} seed={BSEED} cluster=patient/group', **{k: v for k, v in extra.items() if k != 'did_pairs'}})
            return out
        have = lambda route, s, ds, role='selected': (bb, role, route, s, ds) in preds
        for ds in DS:
            s3 = [s for s in (42, 43, 44) if all(have(r, s, ds) for r in ROUTES)]
            if s3:
                for a, b in [('Mixed', 'Real'), ('SynPre', 'Real'), ('SynPre', 'Mixed')]:
                    con += contrast([preds[(bb, 'selected', a, s, ds)] for s in s3], [preds[(bb, 'selected', b, s, ds)] for s in s3], s3, ds,
                                    f'{ROUTES[a]} minus {ROUTES[b]}', {'epsilon': 0.1, 'lr_a': dec[a]['selected_lr'], 'lr_b': dec[b]['selected_lr']})
            for a, b, lab_ in [('SynPre', 'SynOnly', 'SynPre+RealFT minus Synthetic-only head'), ('SynPre', 'Real', 'SynPre+RealFT minus Real-only'), ('SynPre', 'Mixed', 'SynPre+RealFT minus Real+Syn')]:
                sx = [s for s in range(42, 52) if have(a, s, ds) and have(b, s, ds)]
                if sx and (b == 'SynOnly' or len(sx) > len(s3)):
                    con += contrast([preds[(bb, 'selected', a, s, ds)] for s in sx], [preds[(bb, 'selected', b, s, ds)] for s in sx], sx, ds, lab_,
                                    {'epsilon': 0.1, 'note': 'all available common seeds' + ('; b = non-private synthetic-only stage-1 head (0 real records)' if b == 'SynOnly' else '')})
            s10 = [s for s in range(42, 52) if have('Mixed', s, ds) and have('Real', s, ds)]
            if len(s10) > len(s3):
                con += contrast([preds[(bb, 'selected', 'Mixed', s, ds)] for s in s10], [preds[(bb, 'selected', 'Real', s, ds)] for s in s10], s10, ds,
                                'Real+Syn minus Real-only', {'epsilon': 0.1, 'lr_a': dec['Mixed']['selected_lr'], 'lr_b': dec['Real']['selected_lr'], 'note': 'ten-seed extension'})
            # ---- LR-matched sensitivity (all routes at the Table-2 LR 1e-3), only where a selected LR differs from 1e-3
            def p13(route, s):
                role = 'selected' if dec[route]['selected_lr'] == 1e-3 else 'lr1e-3_sensitivity'
                return preds.get((bb, role, route, s, ds))
            if any(dec[r]['selected_lr'] != 1e-3 for r in ROUTES):
                s3m = [s for s in (42, 43, 44) if all(p13(r, s) is not None for r in ROUTES)]
                for a, b in [('Mixed', 'Real'), ('SynPre', 'Real'), ('SynPre', 'Mixed')]:
                    if s3m and (dec[a]['selected_lr'] != 1e-3 or dec[b]['selected_lr'] != 1e-3):
                        con += contrast([p13(a, s) for s in s3m], [p13(b, s) for s in s3m], s3m, ds, f'{ROUTES[a]} minus {ROUTES[b]} [both LR 1e-3, sensitivity]',
                                        {'epsilon': 0.1, 'lr_a': 1e-3, 'lr_b': 1e-3, 'note': 'LR-matched sensitivity; not the validation-selected configuration'})
                for a, b in [('Mixed', 'Real'), ('SynPre', 'Real')]:
                    ss = [s for s in s3m if (bb, 1, a, s) in E1 and (bb, 1, b, s) in E1]
                    if not ss or (dec[a]['selected_lr'] == 1e-3 and dec[b]['selected_lr'] == 1e-3): continue
                    e1 = {(r, s): load(E1[(bb, 1, r, s)], bb, ds) for r in (a, b) for s in ss}
                    did += contrast([p13(a, s) for s in ss] + [e1[(b, s)] for s in ss], [p13(b, s) for s in ss] + [e1[(a, s)] for s in ss], ss, ds,
                                    f'[{ROUTES[a]} minus {ROUTES[b]}] at eps0.1 minus same at eps1 [both LR 1e-3, sensitivity]',
                                    {'did_pairs': True, 'interpretation': 'positive = larger advantage at eps 0.1 than at eps 1'})
            # ---- eps 0.1 vs eps 1 (accepted Table-2 runs), seeds 42-44, same bootstrap draws
            for a, b in [('Mixed', 'Real'), ('SynPre', 'Real')]:
                ss = [s for s in s3 if (bb, 1, a, s) in E1 and (bb, 1, b, s) in E1]
                if not ss: continue
                e1 = {(r, s): load(E1[(bb, 1, r, s)], bb, ds) for r in (a, b) for s in ss}
                A = [preds[(bb, 'selected', a, s, ds)] for s in ss] + [e1[(b, s)] for s in ss]
                Bl = [preds[(bb, 'selected', b, s, ds)] for s in ss] + [e1[(a, s)] for s in ss]
                did += contrast(A, Bl, ss, ds, f'[{ROUTES[a]} minus {ROUTES[b]}] at eps0.1 minus same at eps1',
                                {'did_pairs': True, 'interpretation': 'positive = larger advantage at eps 0.1 than at eps 1'})
    write('EPS01_PER_SEED_RESULTS.csv', per); write('EPS01_SUMMARY.csv', summ); write('EPS01_PAIRED_CONTRASTS.csv', con + did)
    write('EPS01_RUN_INVENTORY_AND_ACCOUNTING.csv', inv)
    # ---- Table 2 block
    L = [r'% epsilon = 0.1 block for tab:absolute_main (generated by scripts/eps01_analyze.py; seeds 42-44 for every row,',
         r'% matching the existing three-seed table; ten-seed Real/Real+Syn values are in EPS01_SUMMARY.csv).',
         r'% Column order follows the request: Model & eps & delta & LR & n & CBIS AUROC & CBIS AUPRC & BCDR AUROC & BCDR AUPRC.',
         r'% The manuscript source was not available on disk: match its exact model labels/rules before pasting.']
    names = {'swin': 'Swin-T', 'dino': 'DINOv3 ViT-S/16'}
    for bb in ['swin', 'dino']:
        for route in ROUTES:
            g = {ds: next((x for x in summ if x['backbone'] == bb and x['route'] == ROUTES[route] and x['role'] == 'selected' and x['dataset'] == ds and x['seed_set'] == 'seeds42-44'), None) for ds in DS}
            if not all(g.values()): continue
            lr = g['cbis_ddsm']['lr']; e = int(round(np.log10(lr)))
            c = lambda x, k: f"${x[k + '_mean']:.3f} \\pm {x[k + '_sd_ddof1']:.3f}$"
            L.append(f"{names[bb]} {ROUTES[route]} & $0.1$ & $10^{{-4}}$ & $10^{{{e}}}$ & {g['cbis_ddsm']['n']} & {c(g['cbis_ddsm'], 'auroc')} & {c(g['cbis_ddsm'], 'auprc_mal')} & {c(g['bcdr'], 'auroc')} & {c(g['bcdr'], 'auprc_mal')} \\\\")
    (ROOT / 'EPS01_TABLE2_BLOCK.tex').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
