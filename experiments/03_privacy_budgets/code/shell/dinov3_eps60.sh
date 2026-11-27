#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 82e362b1dc53890f48d84c4430c2dca351cbaae9e9c3d9a41473e48477b9275b
# Lane D (user 2026-11-13, CPU): DINOv3 ViT-S/16 frozen-feature head, eps 60.
#  1. gate GD60: DINOv3 Real eps60 seed42 lr1e-5 rerun must equal the accepted run (max |dp| = 0, best-head sha256, selected epoch,
#     full-run eps); otherwise lane D stops.
#  2. Real, Mixed x lr {1e-4, 1e-3, 1e-2} x seeds 42-44 (18 runs). lr 1e-5 candidates = accepted DINOv3 eps-60 runs.
#  3. P2b-style rule -> DECISION_LANE_D_matched.json (timestamped): best lr per arm by seed-mean VALIDATION benign AUPRC (s42-44);
#     run Real matched schedule (bs 34) at Mixed's best lr (and at Real's best lr if different) x s42-44 only if Mixed - Real TEST AUROC
#     at those best lrs is > 0 (seed mean) with >= 2/3 seeds > 0 on CBIS-DDSM or BCDR. Test AUROC decides only run / no run.
# Same trainer (sha256 checked against the P1 / lane-B record) and features as P1 and lane B.
set -u
B=$MDP_RESULTS/paper_final/eps1_followup; D=$B/dinov3_eps60_runs; mkdir -p $D
PY=$MDP_PYTHON; TR=$MDP_RESULTS/paper_final/task5_dinov3_missing_arms/scripts/dinov3_train_head_arms.py
R=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1; FEAT=$R/features/dinov3_vits16_lvd1689m_cls_features.pt
sha256sum $TR > $B/logs/LANE_D_TRAINER_SHA256.txt
[ "$(cut -d' ' -f1 $B/logs/LANE_D_TRAINER_SHA256.txt)" = "$(cut -d' ' -f1 $MDP_RESULTS/paper_final/lr_tuning_extension/logs/DINOV3_TRAINER_SHA256.txt)" ] || { echo "TRAINER CHANGED vs P1"; exit 2; }
[ "$(sha256sum $FEAT | cut -d' ' -f1)" = "$(cat $R/features/FEATURES_SHA256)" ] || { echo "FEATURE MISMATCH"; exit 1; }
run() { ID=$1; LR=$2; shift 2; [ -f $D/$ID/test_metrics.json ] && { echo "skip $ID"; return 0; }
  echo "=== $ID $(date -Iseconds)"; CUDA_VISIBLE_DEVICES="" $PY $TR --features $FEAT --out_dir $D/$ID --threads 4 --lr $LR "$@" > $B/logs/$ID.log 2>&1; rc=$?
  $PY -c "import json,sys; a=json.load(open('$D/$ID/test_metrics.json'))['args']['lr']; ok=abs(a-$LR)<1e-15; print('LR_CHECK $ID requested $LR recorded',a,'OK' if ok else 'MISMATCH'); sys.exit(0 if ok else 1)" || { echo "LR MISMATCH $ID"; touch $B/STOP_LANE_D; }
  echo "rc=$rc $(date -Iseconds) $ID"; }
export -f run; export B D PY TR FEAT
run GD60_DINOV3_real_eps60_lr1e-5_seed42 1e-5 --arm real --epsilon 60 --seed 42 --batch_size 128 --expect_n 1104
$PY - <<P > $B/logs/GD60_GATE_RESULT.json || { echo "GD60 FAILED - lane D stopped"; cat $B/logs/GD60_GATE_RESULT.json; exit 3; }
import json, csv, sys
n = '$D/GD60_DINOV3_real_eps60_lr1e-5_seed42'; o = '$R/runs/DINOV3_real_vits16_mlp_head_dp_eps60_seed42'
a, b = json.load(open(n + '/test_metrics.json')), json.load(open(o + '/test_metrics.json'))
pa = {(r['dataset'], r['relative_path']): float(r['p_malignant']) for r in csv.DictReader(open(n + '/test_predictions.csv'))}
pb = {(r['dataset'], r['relative_path']): float(r['p_malignant']) for r in csv.DictReader(open(o + '/test_predictions.csv'))}
mx = max(abs(pa[k] - pb[k]) for k in pb) if sorted(pa) == sorted(pb) else None
res = {'gate': 'GD60', 'arm': 'DINOv3 Real', 'eps': 60, 'lr': 1e-5, 'seed': 42, 'reference': o, 'max_abs_prob_diff': mx,
       'best_head_sha256_equal': a['best_head_sha256'] == b['best_head_sha256'], 'selected_epoch_new_old': [a['selected_epoch_0based'], b['selected_epoch_0based']],
       'eps_full_new_old': [a['epsilon_full_run'], b['epsilon_full_run']]}
res['REPRODUCES'] = mx == 0.0 and res['best_head_sha256_equal'] and a['selected_epoch_0based'] == b['selected_epoch_0based'] and a['epsilon_full_run'] == b['epsilon_full_run']
print(json.dumps(res, indent=1)); sys.exit(0 if res['REPRODUCES'] else 1)
P
cat $B/logs/GD60_GATE_RESULT.json
for lr in 1e-3 1e-2 1e-4; do for s in 42 43 44; do
  echo "DINOV3_real_eps60_lr${lr}_seed$s $lr --arm real --epsilon 60 --seed $s --batch_size 128 --expect_n 1104"
  echo "DINOV3_realsyn_eps60_lr${lr}_seed$s $lr --arm realsyn --epsilon 60 --seed $s --batch_size 128 --expect_n 4104"
done; done | xargs -P 4 -L 1 bash -c '[ -f $B/STOP_LANE_D ] && exit 0; run "$@"' _
[ -f $B/STOP_LANE_D ] && { echo "STOP_LANE_D present; no decision"; exit 4; }
# P2b-style decision (validation picks lr; test AUROC only decides run / no run)
$PY - <<P > $B/logs/lane_d_decision.out
import json, datetime
from pathlib import Path
D, R = Path('$D'), Path('$R/runs')
LRS = ['1e-5', '1e-4', '1e-3', '1e-2']; S = (42, 43, 44)
def d(arm, lr, s):
    if lr == '1e-5':
        return R / f"DINOV3_{'real' if arm == 'Real' else 'realsyn'}_vits16_mlp_head_dp_eps60_seed{s}"
    return D / f"DINOV3_{'real' if arm == 'Real' else 'realsyn'}_eps60_lr{lr}_seed{s}"
tm = lambda p: json.load(open(p / 'test_metrics.json'))
val = {(a, lr): sum(tm(d(a, lr, s))['val_auprc_benign_selected'] for s in S) / 3 for a in ('Real', 'Mixed') for lr in LRS}
best = {a: max(LRS, key=lambda lr: (val[(a, lr)], -float(lr))) for a in ('Real', 'Mixed')}
res = {}
for ds, k in (('cbis_ddsm', 'cbis_test'), ('bcdr', 'bcdr_test')):
    diff = [tm(d('Mixed', best['Mixed'], s))['test'][k]['auroc'] - tm(d('Real', best['Real'], s))['test'][k]['auroc'] for s in S]
    res[ds] = {'per_seed_test_auroc_diff': diff, 'mean': sum(diff) / 3, 'n_pos': sum(x > 0 for x in diff)}
run = any(r['mean'] > 0 and r['n_pos'] >= 2 for r in res.values())
out = {'lane': 'D', 'backbone': 'dinov3_vits16', 'eps': 60,
       'rule': 'best lr per arm = highest seed-mean VALIDATION benign AUPRC (selected ckpt, s42-44, candidates 1e-5..1e-2); RUN Real matched schedule '
               'if on CBIS-DDSM or BCDR the seed-mean Mixed - Real TEST AUROC at those lrs is > 0 and >= 2/3 seeds > 0. Test AUROC decides only run / no run.',
       'val_means': {f'{a}@{lr}': v for (a, lr), v in val.items()}, 'best_lr': best,
       'best_at_grid_edge': {a: best[a] in ('1e-5', '1e-2') for a in best}, 'mixed_minus_real_at_best_lr': res,
       'decision': 'RUN' if run else 'NOT RUN (no gain to explain)',
       'matched_lrs_if_run': sorted({best['Mixed'], best['Real']}, key=LRS.index), 'decided_at': datetime.datetime.now().isoformat()}
json.dump(out, open('$B/launcher/DECISION_LANE_D_matched.json', 'w'), indent=1)
print(out['decision'], ' '.join(out['matched_lrs_if_run']) if run else '')
P
cat $B/launcher/DECISION_LANE_D_matched.json
read DEC LRS_M <<< "$(cat $B/logs/lane_d_decision.out)"
if [ "$DEC" = RUN ]; then
  for lr in $LRS_M; do for s in 42 43 44; do
    echo "DINOV3_M1_real_bs34_eps60_lr${lr}_seed$s $lr --arm real --epsilon 60 --seed $s --batch_size 34 --expect_n 1104"
  done; done | xargs -P 4 -L 1 bash -c '[ -f $B/STOP_LANE_D ] && exit 0; run "$@"' _
fi
echo "LANE D ALL DONE $(date -Iseconds)"
