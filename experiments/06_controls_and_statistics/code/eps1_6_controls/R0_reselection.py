#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a12dc1439c7c9ae765e5368cad623aaddfb34ff54caa6f9b55621e9634d78c30
"""Lane R0 re-selection (no training). Accepted tuned runs: Swin-T, lr 1e-3, eps 1 and eps 6, Real / Real matched schedule / Mixed, seeds 42-51.
What is stored per run: per-epoch validation METRIC histories (benign AUPRC, AUROC, malignant AUPRC, loss, eps) and head-only state dicts for
the best epoch by benign AUPRC and by AUROC inside the eps window, plus the final epoch. Per-epoch checkpoints and per-epoch validation
predictions are NOT stored.
 (a) validation malignant-positive AUROC: the stored rc_head_auroc_gate.pt is exactly this selection (binary AUROC is the same for either
     positive class) -> evaluated for all 60 runs on cached frozen-backbone features (max |dp| vs the evaluator < 1e-6, validated).
 (b) validation malignant-positive AUPRC: the selected epoch is known from the stored history for every run, but its head is stored only if
     that epoch coincides with a stored head, or (seeds 42-44) in the bit-identical Lane R2 rerun, which saves rc_head_auprc_mal_gate.pt.
Usage: R0_reselection.py <export_dir>"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import r_lib as L
import r_headeval as H
NAME = {'Real': 'Real', 'RealMatched': 'Real, matched schedule', 'Mixed': 'Mixed'}
ex = Path(sys.argv[1]) / 'LANE_R0_FACTS'; ex.mkdir(parents=True, exist_ok=True)
L.access_log('R0_reselection: reads stored test predictions of the 60 accepted tuned runs (eps 1 / 6, lr 1e-3) and evaluates stored heads on the test sets')


def gate_sel(tr, key, eps):
    """epoch (0-based) with the highest tr[key] inside the eps window; ties -> lower validation loss, then earlier (the trainer's rule)"""
    best = None
    for i, (v, e, lo) in enumerate(zip(tr[key], tr['epsilon'], tr['val_loss'])):
        if 0.75 * eps <= e <= 1.05 * eps and v is not None and (best is None or v > best[0] or (v == best[0] and lo < best[1])):
            best = (v, lo, i)
    return best[2]


def head_run(d, arm, eps, s, sd, ep, label):
    P = {'best': {ds: {k: (y, p) for k, (y, p, _) in H.predict(sd, ds)[0].items()} for ds, _ in L.DSN}}
    return L.Run(d, arm, eps, '1e-3', s, name=NAME[arm], source=label, preds=P, sel_epoch=ep)


ACC, RA, RB, inv, rows = {}, {}, {}, [], []
for eps in (1, 6):
    for arm in NAME:
        for s in L.S10:
            d = L.acc_eps1(arm, '1e-3', s) if eps == 1 else L.acc_eps6(arm, '1e-3', s)
            r = L.Run(d, arm, eps, '1e-3', s, name=NAME[arm], source='accepted rule (validation benign AUPRC)'); ACC[(eps, arm, s)] = r
            tr = r.tr; rs = tr['rc_selections']
            ea = gate_sel(tr, 'val_auroc', eps); eb = gate_sel(tr, 'val_auprc_other_class', eps)
            assert ea == rs['auroc_gate']['epoch_index0'] and gate_sel(tr, 'val_auprc', eps) == r.ep, (d, ea, rs['auroc_gate'])
            sd, ep = H.load_head(d, 'auroc_gate'); assert ep == ea
            RA[(eps, arm, s)] = head_run(d, arm, eps, s, sd, ea, '(a) re-selected by validation malignant-positive AUROC (stored head)')
            src_b = None
            if eb == r.ep:
                sd_b, src_b = H.load_head(d, 'best')[0], 'same epoch as the accepted selection'
            elif eb == ea:
                sd_b, src_b = sd, 'same epoch as the AUROC selection (stored head)'
            elif eb == 299:
                sd_b, src_b = H.load_head(d, 'final')[0], 'final epoch (stored head)'
            else:
                r2 = L.RUNS / 'R2' / f'{arm}_eps{eps}_lr1e-3_seed{s}'
                chk = r2 / 'R2_BIT_IDENTITY_CHECK.json'
                if (r2 / 'rc_head_auprc_mal_gate.pt').exists() and chk.exists() and json.load(open(chk))['REPRODUCES']:
                    sd_b, e2 = H.load_head(r2, 'auprc_mal_gate'); assert e2 == eb, (r2, e2, eb); src_b = 'bit-identical Lane R2 rerun (rc_head_auprc_mal_gate.pt)'
            if src_b:
                RB[(eps, arm, s)] = head_run(d, arm, eps, s, sd_b, eb, '(b) re-selected by validation malignant-positive AUPRC: ' + src_b)
            inv.append({'eps_target': eps, 'arm': NAME[arm], 'seed': s, 'run': d.name, 'per_epoch_checkpoints_stored': False, 'per_epoch_validation_predictions_stored': False,
                        'per_epoch_validation_metric_history_stored': True, 'stored_heads': 'selected (benign AUPRC), AUROC-selected, final epoch',
                        'epoch_accepted_rule_1based': r.ep + 1, 'epoch_rule_a_val_auroc_1based': ea + 1, 'epoch_rule_b_val_malignant_auprc_1based': eb + 1,
                        'rule_a_head_available': True, 'rule_b_head_available': bool(src_b), 'rule_b_head_source': src_b or 'not stored'})
            for tag, x in (('accepted', r), ('a_val_auroc', RA[(eps, arm, s)]), ('b_val_malignant_auprc', RB.get((eps, arm, s)))):
                if x is not None:
                    rows.append({'selection_rule': tag, **{k: v for k, v in x.row().items() if not k.endswith('_final_epoch') and not k.startswith('VERIFY') and k not in ('final_epoch_available', 'note_auprc_ben', 'n_test_predictions_exactly_0_or_1', 'val_auprc_benign_selected')}})
con = []
for eps in (1, 6):
    for tag, D in (('accepted rule: validation benign AUPRC (reference)', ACC), ('(a) validation malignant-positive AUROC', RA), ('(b) validation malignant-positive AUPRC', RB)):
        for x, y in (('Mixed', 'Real'), ('Mixed', 'RealMatched')):
            A = {s: D[(eps, x, s)] for s in L.S10 if (eps, x, s) in D}; B = {s: D[(eps, y, s)] for s in L.S10 if (eps, y, s) in D}
            if not A or not B:
                con.append({'block': 'R0_RESELECTION', 'eps_target': str(eps), 'setting': tag, 'contrast': f'{NAME[x]} - {NAME[y]}', 'note': 'not computed: no run has the head for this rule'}); continue
            common = sorted(set(A) & set(B))
            # rule (b): only seeds 42-44 have the head for every run (bit-identical Lane R2 reruns); other seeds have it only by coincidence of epochs and are not used
            sets = [('seeds 42-51', L.S10), ('seeds 45-51 only', L.S7)] if len(common) == 10 else [('seeds 42-44 (the only seeds with the head stored for every run)', L.S3)]
            con += L.contrast('R0_RESELECTION', tag, A, B, cks=('best',), seed_sets=sets,
                              note='' if D is ACC else 'head-only evaluation on cached frozen-backbone features (max |dp| vs evaluator < 1e-6)')
L.dump(inv, ex / 'PER_EPOCH_STORAGE_AND_RESELECTED_EPOCHS.csv'); L.dump(rows, ex / 'PER_RUN.csv'); L.dump(con, ex / 'CONTRASTS.csv')
print('rule (b) heads available:', len(RB), 'of 60;', sum(1 for r in inv if r['epoch_rule_a_val_auroc_1based'] == r['epoch_accepted_rule_1based']), 'runs have rule (a) epoch = accepted epoch')
L.show(con)
