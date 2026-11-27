#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 6b1e0856ab54a1bf8af420b063854128f3e68f76035cd35335ea181b0966c4e0
"""Analysis of the delta=1 zero-noise boundary. Existing delta<1 / non-private results are read, never rewritten.
Bootstrap = accepted paired patient/group bootstrap (rc_stats_fast.paired_bootstrap_all, B=1000, seed 20261109, cluster=True)."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; BASE = ROOT.parents[1]
EXT = BASE / 'analysis/midl_delta_extended_20261116'
RUNS = Path('$MDP_RESULTS/paper_final/delta1_boundary/runs')
sys.path.insert(0, str(BASE / 'analysis/midl_reviewer_controls_20261109/scripts'))
from rc_stats import load_swin_preds, patient_of
from rc_stats_fast import metrics, paired_bootstrap_all
DS = ('cbis_ddsm', 'bcdr'); MET = ('auroc', 'auprc_mal'); SEEDS = (42, 43, 44); ARMS = ('Real', 'Mixed')
SPE = {'Real': 9, 'Mixed': 33}; NTRAIN = {'Real': 1104, 'Mixed': 4104}


def dump(rows, name):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def fnum(x):
    return None if x in (None, '', 'None') else float(x)


# ---------- existing runs (read-only) ----------
old = list(csv.DictReader(open(EXT / 'DELTA_ALL_RUNS.csv')))
oldsum = list(csv.DictReader(open(EXT / 'DELTA_SUMMARY.csv')))
OLDSRC = {(r['arm'], fnum(r['delta']), int(r['seed'])): Path(r['source_path']) for r in old}

# ---------- new runs ----------
per_seed, missing, pred, predF = [], [], {}, {}
for s in SEEDS:
    for a in ARMS:
        p = RUNS / f'{a}_delta1_sigma0_lr1e-3_seed{s}'
        if not ((p / 'test_metrics_final.json').exists() and (p / 'BOUNDARY_CHECK.json').exists()):
            missing.append(dict(arm=a, seed=s, path=str(p))); continue
        chk = json.loads((p / 'BOUNDARY_CHECK.json').read_text()); assert chk['ALL_OK'], p
        tr = json.loads((p / 'training_results.json').read_text()); tm = json.loads((p / 'test_metrics.json').read_text())
        tmf = json.loads((p / 'test_metrics_final.json').read_text()); dp = tr['rc_dp_setup']; ep = tm['epoch']
        assert ep + 1 == chk['selected_epoch_1based']
        r = dict(arm=a, delta_label=1, privacy_status='zero-noise boundary, no meaningful DP guarantee (accountant eps = inf)', seed=s,
                 noise_multiplier=dp['noise_multiplier'], clipping='Opacus per-example flat L2 clipping, C=1.0',
                 clip_fraction_mean=chk['clip_fraction_mean'], sampling='Poisson (Opacus DPDataLoader)', sample_rate=dp['sample_rate'],
                 expected_batch_size=dp['expected_batch_size_used'], mean_realized_logical_batch=chk['mean_logical_batch'],
                 train_size=dp['n_train'], optimizer='AdamW', learning_rate=tr['rc_args']['learning_rate'], weight_decay=tr['rc_args']['weight_decay'],
                 optimizer_steps=chk['updates'], final_training_epoch=len(tr['train_loss']), selected_epoch_1based=ep + 1,
                 validation_selection_criterion='max validation benign AUPRC over all 300 epochs (tie: lower val loss); eps gate disabled',
                 validation_selected_value=tr['val_auprc'][ep], run_dir=str(p))
        for ds in DS:
            pp = load_swin_preds(p, ds); pred[a, s, ds] = pp; ks = sorted(pp)
            mm = metrics([pp[k][0] for k in ks], [pp[k][1] for k in ks])
            pf = load_swin_preds(p / 'final_epoch', ds); predF[a, s, ds] = pf
            mf = metrics([pf[k][0] for k in ks], [pf[k][1] for k in ks])
            for met in MET:
                stored = tm['datasets'][ds]['malignant']['auc_roc' if met == 'auroc' else 'auc_prc']
                assert abs(mm[met] - stored) < 1e-4, (p, ds, met)
                r[f'{ds}_{met}'] = mm[met]; r[f'{ds}_{met}_final_epoch'] = mf[met]
        per_seed.append(r)
dump(per_seed, 'PER_SEED_RESULTS.csv')
(ROOT / 'MISSING_RUNS.json').write_text(json.dumps(missing, indent=2))

summary = []
for a in ARMS:
    rr = [r for r in per_seed if r['arm'] == a]
    if not rr: continue
    row = dict(arm=a, delta_label=1, sigma=0.0, n_seeds=len(rr), learning_rate=1e-3,
               optimizer_steps=sorted({r['optimizer_steps'] for r in rr}), sample_rate=rr[0]['sample_rate'],
               selected_epochs=[r['selected_epoch_1based'] for r in rr])
    for suf in ('', '_final_epoch'):
        for ds in DS:
            for met in MET:
                v = [r[f'{ds}_{met}{suf}'] for r in rr]
                row[f'{ds}_{met}{suf}_mean'] = float(np.mean(v)); row[f'{ds}_{met}{suf}_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    summary.append(row)
dump(summary, 'SUMMARY_RESULTS.csv')

# ---------- full delta comparison ----------
full = []
STATUS = {'DP': 'ε=6 (RDP, calibrated)', 'weak_privacy_exploratory': 'ε=6 (RDP, calibrated; weak δ, exploratory)'}
for r in oldsum:
    if r['privacy'] == 'NONPRIVATE': continue
    full.append(dict(block='calibrated DP-SGD', delta=float(r['delta']), privacy_status=STATUS[r['privacy']], sigma=float(r['sigma']), model=r['arm'],
                     learning_rate=1e-3, n_seeds=int(r['n_seeds']), **{f'{ds}_{met}_{k}': float(r[f'{ds}_{met}_{k}']) for ds in DS for met in MET for k in ('mean', 'sd')},
                     source='analysis/midl_delta_extended_20261116/DELTA_SUMMARY.csv (unchanged)'))
for r in summary:
    full.append(dict(block='δ = 1 (zero-noise boundary, no meaningful DP guarantee)', delta=1.0,
                     privacy_status='no meaningful DP guarantee; σ=0 chosen explicitly; accountant ε=∞', sigma=0.0, model=r['arm'], learning_rate=1e-3,
                     n_seeds=r['n_seeds'], **{f'{ds}_{met}_{k}': r[f'{ds}_{met}_{k}'] for ds in DS for met in MET for k in ('mean', 'sd')},
                     source='analysis/midl_delta1_boundary/SUMMARY_RESULTS.csv'))
for a in ('RealMatched',):
    full.append(dict(block='δ = 1 (zero-noise boundary, no meaningful DP guarantee)', delta=1.0, privacy_status='not run (not requested)', sigma=None, model=a,
                     learning_rate=1e-3, n_seeds=0, source='-'))
for r in oldsum:
    if r['privacy'] != 'NONPRIVATE': continue
    full.append(dict(block='reference only: previous non-private runs (ordinary minibatch training; NOT part of the δ sweep)', delta=None,
                     privacy_status='non-private (no clipping, no Poisson sampling, no accountant)', sigma=0.0, model=r['arm'], learning_rate=1e-3,
                     n_seeds=int(r['n_seeds']), **{f'{ds}_{met}_{k}': float(r[f'{ds}_{met}_{k}']) for ds in DS for met in MET for k in ('mean', 'sd')},
                     source='analysis/midl_delta_extended_20261116/DELTA_SUMMARY.csv (unchanged)'))
dump(full, 'DELTA_FULL_COMPARISON.csv')

# ---------- paired contrasts ----------
def P(a, d, s, ds, final=False):
    if d == 1.0:
        return (predF if final else pred)[a, s, ds]
    p = OLDSRC[a, d, s]
    return load_swin_preds(p / 'final_epoch' if final else p, ds)


def have(a, d):
    return all((a, s, 'bcdr') in pred for s in SEEDS) if d == 1.0 else all((a, d, s) in OLDSRC for s in SEEDS)


old_contr = {(r['arm_a'], fnum(r['delta_a']), r['arm_b'], fnum(r['delta_b']), r['dataset'], r['metric']): r
             for r in csv.DictReader(open(EXT / 'DELTA_PAIRED_CONTRASTS.csv'))}
pairs = [('PRIMARY: Real+Syn vs standard Real at δ=1', 'Mixed', 1.0, 'Real', 1.0, False),
         ('secondary (final epoch 300): Real+Syn vs standard Real at δ=1', 'Mixed', 1.0, 'Real', 1.0, True),
         ('δ=1 vs δ=0.1, same arm (selected checkpoints)', 'Real', 1.0, 'Real', .1, False),
         ('δ=1 vs δ=0.1, same arm (selected checkpoints)', 'Mixed', 1.0, 'Mixed', .1, False),
         ('δ=1 vs δ=0.1, same arm (final epoch 300)', 'Real', 1.0, 'Real', .1, True),
         ('δ=1 vs δ=0.1, same arm (final epoch 300)', 'Mixed', 1.0, 'Mixed', .1, True),
         ('reference: Real+Syn vs standard Real at δ=0.1 (recomputed; must match existing CSV)', 'Mixed', .1, 'Real', .1, False),
         ('reference: Real+Syn vs standard Real at δ=0.1 (final epoch 300)', 'Mixed', .1, 'Real', .1, True),
         ('protocol effect: δ=1 DP-SGD(σ=0) minus previous non-private run, same arm', 'Real', 1.0, 'Real', None, False),
         ('protocol effect: δ=1 DP-SGD(σ=0) minus previous non-private run, same arm', 'Mixed', 1.0, 'Mixed', None, False)]
contr = []
if '--bootstrap' in sys.argv:
    for label, a, d, b, e, final in pairs:
        if not (have(a, d) and have(b, e)): continue
        for ds in DS:
            pa = [P(a, d, s, ds, final) for s in SEEDS]; pb = [P(b, e, s, ds, final) for s in SEEDS]; ks = sorted(pa[0])
            for pp in pa + pb:
                assert sorted(pp) == ks and all(pp[k][0] == pa[0][k][0] for k in ks)
            boot = paired_bootstrap_all(ks, pa, pb, B=1000, seed=20261109, cluster=True)
            y = [pa[0][k][0] for k in ks]
            for met in MET:
                v = np.array([metrics(y, [pa[i][k][1] for k in ks])[met] - metrics(y, [pb[i][k][1] for k in ks])[met] for i in range(3)])
                mu = v.mean(); sd = v.std(ddof=1); half = t.ppf(.975, 2) * sd / np.sqrt(3)
                row = dict(comparison=label, arm_a=a, delta_a=d, arm_b=b, delta_b=e if e is not None else 'NONPRIVATE', checkpoint='final epoch 300' if final else 'validation-selected',
                           dataset=ds, metric=met, mean_difference=mu, test_group_boot95_low=boot[met][1], test_group_boot95_high=boot[met][2],
                           boot_excludes_zero=bool(boot[met][1] > 0 or boot[met][2] < 0), bootstrap_valid_resamples=boot[met][3],
                           seed_sd=sd, seed_t95_low=mu - half, seed_t95_high=mu + half, seed42=v[0], seed43=v[1], seed44=v[2],
                           test_groups=len(set(map(patient_of, ks))), group_source='patient IDs' if ds == 'cbis_ddsm' else 'reconstructed patients')
                if label.startswith('reference: Real+Syn vs standard Real at δ=0.1 (recomputed'):
                    o = old_contr[('Mixed', .1, 'Real', .1, ds, met)]
                    row['matches_existing_csv'] = all(abs(float(o[k]) - row[k]) < 1e-12 for k in ('mean_difference', 'test_group_boot95_low', 'test_group_boot95_high'))
                    assert row['matches_existing_csv'], (ds, met)
                contr.append(row)
    dump(contr, 'PAIRED_CONTRASTS.csv')

# ---------- figure ----------
C = {'Real': '#2a78d6', 'Mixed': '#eb6834'}; MK = {'Real': 'o', 'Mixed': 's'}; LBL = {'Real': 'Real (standard)', 'Mixed': 'Real+Syn'}
fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
for j, ds in enumerate(DS):
    for i, met in enumerate(MET):
        ax = axs[i, j]
        for a in ARMS:
            rr = sorted([r for r in full if r['model'] == a and r['block'] == 'calibrated DP-SGD'], key=lambda r: r['delta'])
            off = 0.93 if a == 'Real' else 1.07
            ax.errorbar([r['delta'] * off for r in rr], [r[f'{ds}_{met}_mean'] for r in rr], yerr=[r[f'{ds}_{met}_sd'] for r in rr], color=C[a], marker=MK[a],
                        ms=6, lw=2, capsize=3, label=f'{LBL[a]}, DP-SGD ε=6')
            b = [r for r in full if r['model'] == a and r['delta'] == 1.0 and r.get('n_seeds')]
            if b:
                ax.errorbar([off], [b[0][f'{ds}_{met}_mean']], yerr=[b[0][f'{ds}_{met}_sd']], color=C[a], marker=MK[a], ms=8, mfc='white', mew=2, capsize=3,
                            ls='none', label=f'{LBL[a]}, δ=1 boundary (σ=0)')
            n = [r for r in full if r['model'] == a and r['delta'] is None]
            if n:
                ax.axhline(n[0][f'{ds}_{met}_mean'], color=C[a], ls=':', lw=1.5, label=f'{LBL[a]}, previous non-private (ordinary SGD)')
        ax.axvline(0.35, color='0.55', lw=1, ls='--'); ax.axvspan(.005, .2, color='0.85', alpha=.4, lw=0)
        ax.set_xscale('log'); ax.set_xlim(5e-8, 2.2); ax.grid(alpha=.25, lw=.6)
        ax.set_title(f"{'CBIS-DDSM' if ds == 'cbis_ddsm' else 'BCDR (external)'}: {'AUROC' if met == 'auroc' else 'malignant AUPRC'}", fontsize=10)
        if i == 1: ax.set_xlabel('δ   (δ=1: zero-noise boundary, no meaningful DP guarantee)')
        if j == 0: ax.set_ylabel('mean ± sample SD (3 seeds)')
axs[0, 0].text(.012, .98, 'weak δ', transform=axs[0, 0].get_xaxis_transform(), va='top', fontsize=8, color='0.35')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False)
fig.suptitle('Frozen Swin-T, lr 1e-3: δ response incl. δ=1 zero-noise boundary (hollow markers)', fontsize=11)
fig.tight_layout(rect=(0, .08, 1, .96)); fig.savefig(ROOT / 'DELTA_ABLATION.pdf'); fig.savefig(ROOT / 'DELTA_ABLATION.png', dpi=150); plt.close(fig)
print(f'new runs complete: {len(per_seed)}/6; missing {len(missing)}; contrasts {len(contr)}')
