#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 045c1195844c8b95ce7b09e50f7777cdfd066a52647f52f732615b3aafcaa9ec
"""Shared analysis helpers for the reviewer controls of the eps-1 result (CPU, read-only on every run).
Same conventions as eps1_followup/scripts/analyze_core_swin.py:
  * reported metrics = the evaluator's stored values on the full test sets; AUROC + malignant AUPRC re-verified from per-image predictions.
    When CBIS-DDSM is restricted to a patient subset (Lane R1: REP), all three metrics are recomputed from the per-image predictions of
    that subset (benign AUPRC from 1 - p_malignant).
  * SEED_T95 (df = n - 1), TEST_BOOT95_IMAGE (BCDR only), TEST_BOOT95_PATIENT (CBIS patient IDs / BCDR reconstructed groups), never pooled;
    B = 1000, seed 20261109 (rc_stats_fast.paired_bootstrap_all, the accepted implementation).
  * per-image predictions are never exported.
"""
import csv, json, re, glob, sys
from pathlib import Path
import numpy as np
from scipy import stats as st
sys.path.insert(0, '$MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts')
from rc_stats import load_swin_preds, patient_of
from rc_stats_fast import metrics, paired_bootstrap_all, MET
from opacus.accountants.utils import get_noise_multiplier
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

ROOT = Path('$MDP_RESULTS/paper_final/eps1_reviewer_controls'); RUNS = ROOT / 'runs'
PF = Path('$MDP_RESULTS/paper_final')
FU = PF / 'eps1_followup/swin_runs'; LREXT = PF / 'lr_tuning_extension/swin_runs'; T1 = PF / 'task1_lr_check/runs'
DSN = (('cbis_ddsm', 'CBIS-DDSM'), ('bcdr', 'BCDR'))
S3, S7 = (42, 43, 44), tuple(range(45, 52)); S10 = S3 + S7


def acc_eps1(arm, lr, s):
    """accepted Swin-T eps-1 run (follow-up run if present, else lr-extension run)"""
    d = FU / f'{arm}_eps1_lr{lr}_seed{s}'
    return d if (d / 'test_metrics_final.json').exists() else LREXT / f'{arm}_eps1_lr{lr}_seed{s}'


def acc_eps6(arm, lr, s):
    """accepted Swin-T eps-6 tuned run: Task 1 (seeds 42-44) or lr-extension P3 (seeds 45-51)"""
    return T1 / f'{arm}_lr{lr}_eps6_seed{s}' if s <= 44 else LREXT / f'{arm}_eps6_lr{lr}_seed{s}'


def stored(f):
    j = json.load(open(f))
    return {ds: {'auroc': j['datasets'][ds]['malignant']['auc_roc'], 'auprc_mal': j['datasets'][ds]['malignant']['auc_prc'],
                 'auprc_ben': j['datasets'][ds]['benign']['auc_prc'], 'n': j['datasets'][ds]['malignant']['test_samples']} for ds, _ in DSN}


def rdp_eps(q, sigma, steps, delta=1e-4):
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [128, 256, 512]
    return float(get_privacy_spent(orders=orders, rdp=compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=orders), delta=delta)[0])


def mets(pp, keys):
    return metrics([pp[k][0] for k in keys], [pp[k][1] for k in keys])


class Run:
    """one finished run directory (selected head = best_model.pth, final head = final_epoch/)"""

    def __init__(self, d, arm, eps, lr, seed, name=None, source='', cbis_keys=None, preds=None, sel_epoch=None, extra=None, final_dir=None, final_json=None):
        self.d = Path(d); self.arm, self.eps, self.lr, self.seed = arm, str(eps), lr, seed
        self.name = name or arm; self.source = source; self.cbis_keys = cbis_keys; self.extra = extra or {}
        self.tr = json.load(open(self.d / 'training_results.json'))
        self.dp = self.eps != 'none'
        if preds is None:      # evaluator outputs
            self.tm = json.load(open(self.d / 'test_metrics.json')); self.ep = self.tm['epoch']
            self.P = {'best': {ds: load_swin_preds(self.d, ds) for ds, _ in DSN}}
            self.S = {'best': stored(self.d / 'test_metrics.json')}
            fd = Path(final_dir) if final_dir else self.d / 'final_epoch'; fj = Path(final_json) if final_json else self.d / 'test_metrics_final.json'
            if fj.exists() and (fd / 'predictions_bcdr_test_metrics.csv').exists():
                self.P['final'] = {ds: load_swin_preds(fd, ds) for ds, _ in DSN}
                self.S['final'] = stored(fj)
        else:                  # head-only re-selection (cached-feature evaluation): {'best': {ds: {key: (y, p)}}}
            self.tm = None; self.ep = sel_epoch; self.P = preds; self.S = {}

    def keys(self, ds):
        k = sorted(self.P['best'][ds])
        return [x for x in k if x in self.cbis_keys] if (ds == 'cbis_ddsm' and self.cbis_keys is not None) else k

    def metric(self, ds, m, ck='best'):
        """evaluator's stored value on the full set; recomputed from predictions on a subset or for a re-selected head"""
        if ck in self.S and not (ds == 'cbis_ddsm' and self.cbis_keys is not None):
            return self.S[ck][ds][m]
        return mets(self.P[ck][ds], self.keys(ds))[m]

    def val_selected(self):
        rs = self.tr.get('rc_selections', {}).get('auprc_gate')
        return rs['val'] if rs is not None else self.tr['val_auprc'][self.ep]

    def row(self):
        e = self.tr.get('epsilon') or []
        r = {'backbone': 'swin_t', 'eps_target': self.eps, 'arm_code': self.arm, 'arm': self.name, 'lr': self.lr, 'seed': self.seed, **self.extra,
             'selected_epoch_1based': self.ep + 1, 'val_auprc_benign_selected': round(self.val_selected(), 6),
             'eps_at_selected_checkpoint': round(e[self.ep], 4) if self.dp else 'n/a (no DP)', 'eps_full_run': round(e[-1], 4) if self.dp else 'n/a (no DP)'}
        worst = 0.0; worst_ben = 0.0; sat = 0
        for ds, _ in DSN:
            for m in MET:
                r[f'{ds}_{m}'] = round(self.metric(ds, m), 6)
                r[f'{ds}_{m}_final_epoch'] = round(self.metric(ds, m, 'final'), 6) if 'final' in self.P else 'n/a'
            for ck in self.S:
                ks = sorted(self.P[ck][ds]); mm = mets(self.P[ck][ds], ks)
                worst = max(worst, abs(mm['auroc'] - self.S[ck][ds]['auroc']), abs(mm['auprc_mal'] - self.S[ck][ds]['auprc_mal']))
                worst_ben = max(worst_ben, abs(mm['auprc_ben'] - self.S[ck][ds]['auprc_ben'])); sat += sum(self.P[ck][ds][x][1] in (0.0, 1.0) for x in ks)
        r['VERIFY_auroc_auprcmal_max_abs_diff'] = f'{worst:.1e}' if self.S else 'n/a (head-only evaluation)'
        r['VERIFY_auprcben_max_abs_diff_1minus_p_vs_evaluator'] = f'{worst_ben:.1e}' if self.S else 'n/a'
        r['n_test_predictions_exactly_0_or_1'] = sat
        r['note_auprc_ben'] = ('CBIS-DDSM columns = REP patients only, recomputed from per-image predictions (benign AUPRC from 1 - p_malignant)' if self.cbis_keys is not None else
                               'reported = evaluator value (benign softmax column); 1 - p_malignant recomputation loses resolution near saturation' if worst_ben > 1e-4 else '')
        r['source'] = self.source; r['final_epoch_available'] = 'final' in self.P
        self._worst = worst
        return r

    def config(self, N, bs, C=1.0, extra_checks=None):
        """acceptance checks; N = records in the DP pool, bs = loader batch size -> q = 1 / ceil(N / bs)"""
        tr = self.tr; lr = self.lr
        logs = [Path(p) for p in glob.glob(str(self.d / '*.log')) + glob.glob(str(self.d / 'logs' / '*')) if Path(p).is_file()]
        txt = '\n'.join(p.read_text(errors='ignore') for p in logs)
        m_tp = re.findall(r'Trainable parameters: ([\d,]+)', txt); m_lr = re.findall(r'Learning rates: backbone=([\d.e-]+), head=([\d.e-]+)', txt)
        lr_logged = float(m_lr[-1][1]) if m_lr else None
        ovr = re.findall(r'\[rc\] lr_override: 1e-05 -> ([\d.e-]+)', txt)
        if not hasattr(self, '_worst'):
            self.row()
        chk = {'lr_in_training_log_equals_requested': lr_logged is not None and abs(lr_logged - float(lr)) < 1e-15,
               'lr_override_line_consistent': (float(ovr[-1]) == float(lr)) if lr != '1e-5' else (len(ovr) == 0),
               'trainable_params_296066': bool(m_tp) and m_tp[-1] == '296,066', 'seed_arg': tr['rc_args']['seed'] == self.seed,
               'epochs_300': len(tr['val_auprc']) == 300,
               'test_n_402_1106': self.S['best']['cbis_ddsm']['n'] == 402 and self.S['best']['bcdr']['n'] == 1106,
               'selected_epoch_equals_rc_selection': tr['rc_selections']['auprc_gate']['epoch_index0'] == self.ep,
               'auroc_and_malignant_auprc_reproduce_from_predictions': self._worst < 1e-4}
        c = {'arm_code': self.arm, 'arm': self.name, 'eps_target': self.eps, 'lr': lr, 'seed': self.seed, **self.extra, 'run': self.d.name, 'lr_logged': lr_logged, 'source': self.source,
             'val_folder': tr['rc_args'].get('val_data_path'), 'train_folder': tr['rc_args'].get('data_path')}
        if self.dp:
            e = float(self.eps); spe = -(-N // bs); q = 1.0 / spe; steps = spe * 300; ds_ = tr['rc_dp_setup']; e_list = tr['epsilon']
            sg = get_noise_multiplier(target_epsilon=e, target_delta=1e-4, sample_rate=q, epochs=300, accountant='rdp')
            eps_re = rdp_eps(q, ds_['noise_multiplier'], steps)
            chk.update({'N_train': ds_['n_train'] == N, 'sample_rate_q_1_over_len_loader': abs(ds_['sample_rate'] - q) < 1e-12,
                        'sigma_equals_opacus_calibration': abs(ds_['noise_multiplier'] - sg) < 1e-12, 'steps_per_epoch': ds_['steps_per_epoch'] == spe,
                        f'clip_C_{C:g}': ds_['max_grad_norm'] == C, 'delta_1e-4': tr['rc_args']['delta'] == 1e-4, 'accountant_rdp': tr['rc_args']['dp_accountant'] == 'rdp',
                        'eps_target_arg': tr['rc_args']['epsilon'] == e, 'eps_full_le_target': e_list[-1] <= e + 1e-9,
                        f'eps_selected_in_[{0.75 * e:g},{1.05 * e:g}]': 0.75 * e <= e_list[self.ep] <= 1.05 * e,
                        'eps_recomputed_rdp_equals_logged_full_run': abs(eps_re - e_list[-1]) < 1e-6 * max(1, e)})
            c.update({'N_train': ds_['n_train'], 'q': ds_['sample_rate'], 'sigma': ds_['noise_multiplier'], 'sigma_expected': sg, 'steps': ds_['steps_per_epoch'] * 300,
                      'C': ds_['max_grad_norm'], 'divisor': ds_['expected_batch_size_used'], 'sigma_over_expected_records_per_step': ds_['noise_multiplier'] / (N * q),
                      'eps_full_logged': e_list[-1], 'eps_full_recomputed_rdp': eps_re, 'eps_selected': e_list[self.ep]})
        else:
            chk['no_dp'] = not tr['rc_args'].get('enable_dp', False)
            c['dp_setup_note'] = 'non-private run (no DP-SGD); eps not applicable'
        for k, v in (extra_checks or {}).items():
            chk[k] = v
        for k, v in chk.items():
            c[f'CHECK_{k}'] = bool(v)
        c['ACCEPTED'] = all(chk.values())
        return c


def contrast(block, setting, A, B, note='', cks=('best', 'final'), seed_sets=None, datasets=DSN):
    """A, B: dict seed -> Run (paired by seed). Rows per (seed set, checkpoint, dataset, metric)."""
    out = []; common = sorted(set(A) & set(B))
    if seed_sets is None:
        seed_sets = [('seeds ' + (f'{common[0]}-{common[-1]}' if common else 'none'), tuple(common))]
    a0 = next(iter(A.values())); b0 = next(iter(B.values()))
    for tag, pool in seed_sets:
        ss = [s for s in common if s in pool]
        base = {'block': block, 'eps_target': a0.eps, 'setting': setting, 'contrast': f'{a0.name} - {b0.name}', 'seed_set': tag}
        if len(ss) < 2:
            out.append({**base, 'note': f'not computed: fewer than 2 seeds with both arms ({ss})'}); continue
        n = len(ss); tc = st.t.ppf(0.975, n - 1)
        for ck in cks:
            if not all(ck in A[s].P and ck in B[s].P for s in ss):
                out.append({**base, 'checkpoint': ck, 'note': 'not computed: head not stored for a run'}); continue
            for ds, dn in datasets:
                keys = A[ss[0]].keys(ds); assert all(A[s].keys(ds) == keys and B[s].keys(ds) == keys for s in ss)
                a1 = [A[s].P[ck][ds] for s in ss]; a2 = [B[s].P[ck][ds] for s in ss]
                bp = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=True)
                bi = paired_bootstrap_all(keys, a1, a2, B=1000, cluster=False) if ds == 'bcdr' else None
                for m in MET:
                    d = np.array([A[s].metric(ds, m, ck) - B[s].metric(ds, m, ck) for s in ss]); mu, sd = d.mean(), d.std(ddof=1)
                    ea = [A[s].ep + 1 for s in ss]; eb = [B[s].ep + 1 for s in ss]
                    out.append({**base, 'seeds': f'{ss[0]}-{ss[-1]} (n={n})', 'checkpoint': 'selected' if ck == 'best' else 'final epoch',
                                'dataset': dn + (' (REP patients only)' if ds == 'cbis_ddsm' and A[ss[0]].cbis_keys is not None else ''), 'n_test_images': len(keys), 'metric': m,
                                'mean_first_arm': round(float(np.mean([A[s].metric(ds, m, ck) for s in ss])), 4), 'mean_second_arm': round(float(np.mean([B[s].metric(ds, m, ck) for s in ss])), 4),
                                'per_seed': ' / '.join(f'{v:+.4f}' for v in d), 'mean': round(float(mu), 4), 'sd_ddof1': round(float(sd), 4),
                                'n_seeds_positive': f'{int((d > 0).sum())}/{n}',
                                'SEED_T95': f'[{mu - tc * sd / np.sqrt(n):+.4f}, {mu + tc * sd / np.sqrt(n):+.4f}]',
                                'TEST_BOOT95_IMAGE': f'[{bi[m][1]:+.4f}, {bi[m][2]:+.4f}]' if bi else 'n/a (CBIS: patient bootstrap only)',
                                'TEST_BOOT95_PATIENT': f'[{bp[m][1]:+.4f}, {bp[m][2]:+.4f}]' + (' (reconstructed patient groups)' if ds == 'bcdr' else ' (patient IDs)'),
                                'selected_epochs_first_arm': '/'.join(map(str, ea)) if ck == 'best' else '300', 'selected_epochs_second_arm': '/'.join(map(str, eb)) if ck == 'best' else '300',
                                'note': note})
    return out


def dump(rr, path):
    f = []
    for r in rr:
        f += [k for k in r if k not in f]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=f); w.writeheader(); w.writerows(rr)


def show(con, metrics_=('auroc', 'auprc_mal'), ck='selected'):
    for c in con:
        if c.get('metric') in metrics_ and c.get('checkpoint') == ck:
            print(f"  {c['block'][:14]:14s} {c['setting'][:34]:34s} {c['seed_set'][:16]:16s} {c['contrast'][:46]:46s} {c['dataset'][:14]:14s} {c['metric']:9s} {c['mean']:+.4f} {c['n_seeds_positive']:5s} "
                  f"t{c['SEED_T95']} img{c['TEST_BOOT95_IMAGE'][:18]} pat{c['TEST_BOOT95_PATIENT'][:18]}")
        elif str(c.get('note', '')).startswith('not computed'):
            print('  NOTE', c['block'], c['setting'], c.get('seed_set'), c['contrast'], c.get('checkpoint', ''), c['note'])


def access_log(what):
    import datetime
    with open(ROOT / 'logs' / 'ANALYSIS_ACCESS_LOG.tsv', 'a') as h:
        h.write(f'{datetime.datetime.now().isoformat()}\t{what}\n')
