#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 3c8eed728c286cc1692a2a38784e003e2505c8705c641eb165534899950ce72f
# lr-tuning extension, DINOv3 (CPU): G3 gate, then P1 = 4 arms x lr {1e-4,1e-3,1e-2} x seeds 42-44 at eps 6.
# Trainer: Task-5 dinov3_train_head_arms.py, unchanged (sha256 recorded). lr passed via --lr; verified per run from test_metrics.json args.lr.
set -u
B=$MDP_RESULTS/paper_final/lr_tuning_extension
PY=$MDP_PYTHON; TR=$MDP_RESULTS/paper_final/task5_dinov3_missing_arms/scripts/dinov3_train_head_arms.py
R=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1; FEAT=$R/features/dinov3_vits16_lvd1689m_cls_features.pt
sha256sum $TR > $B/logs/DINOV3_TRAINER_SHA256.txt
[ "$(sha256sum $FEAT | cut -d' ' -f1)" = "$(cat $R/features/FEATURES_SHA256)" ] || { echo "FEATURE MISMATCH"; exit 1; }
run() { ID=$1; LR=$2; shift 2; [ -f $B/dinov3_runs/$ID/test_metrics.json ] && { echo "skip $ID"; return 0; }
  echo "=== $ID $(date -Iseconds)"; CUDA_VISIBLE_DEVICES="" $PY $TR --features $FEAT --out_dir $B/dinov3_runs/$ID --threads 4 --lr $LR "$@" > $B/logs/$ID.log 2>&1; rc=$?
  $PY -c "import json,sys; a=json.load(open('$B/dinov3_runs/$ID/test_metrics.json'))['args']['lr']; ok=abs(a-$LR)<1e-15; print('LR_CHECK $ID requested $LR recorded',a,'OK' if ok else 'MISMATCH'); sys.exit(0 if ok else 1)" || { echo "LR MISMATCH $ID"; touch $B/STOP_DINOV3; }
  echo "rc=$rc $(date -Iseconds) $ID"; }
export -f run; export B PY TR FEAT
# G3 gate: Real eps6 seed 42 lr 1e-5 must reproduce the stored accepted run (best-head sha256 + selected epoch)
run G3_DINOV3_real_eps6_lr1e-5_seed42 1e-5 --arm real --epsilon 6 --seed 42 --batch_size 128 --expect_n 1104
$PY - <<P > $B/logs/G3_GATE_RESULT.txt || { echo "G3 FAILED - P1 not started"; cat $B/logs/G3_GATE_RESULT.txt; exit 3; }
import json,sys
n=json.load(open('$B/dinov3_runs/G3_DINOV3_real_eps6_lr1e-5_seed42/test_metrics.json')); o=json.load(open('$R/runs/DINOV3_real_vits16_mlp_head_dp_eps6_seed42/test_metrics.json'))
ok=n['best_head_sha256']==o['best_head_sha256'] and n['selected_epoch_0based']==o['selected_epoch_0based'] and n['epsilon_full_run']==o['epsilon_full_run']
print('G3 best_head_sha256 equal:',n['best_head_sha256']==o['best_head_sha256'],'| selected epoch equal:',n['selected_epoch_0based']==o['selected_epoch_0based'],'| eps_full equal:',n['epsilon_full_run']==o['epsilon_full_run'],'| PASS' if ok else '| FAIL'); sys.exit(0 if ok else 1)
P
cat $B/logs/G3_GATE_RESULT.txt
# P1: 36 runs, 3 in parallel
for lr in 1e-3 1e-4 1e-2; do for s in 42 43 44; do
  echo "DINOV3_real_eps6_lr${lr}_seed$s $lr --arm real --epsilon 6 --seed $s --batch_size 128 --expect_n 1104"
  echo "DINOV3_realsyn_eps6_lr${lr}_seed$s $lr --arm realsyn --epsilon 6 --seed $s --batch_size 128 --expect_n 4104"
  echo "DINOV3_M1_real_bs34_eps6_lr${lr}_seed$s $lr --arm real --epsilon 6 --seed $s --batch_size 34 --expect_n 1104"
  echo "DINOV3_CPERM_eps6_lr${lr}_seed$s $lr --arm cperm --epsilon 6 --seed $s --batch_size 128 --expect_n 4104"
done; done | xargs -P 3 -L 1 bash -c '[ -f $B/STOP_DINOV3 ] && exit 0; run "$@"' _
echo "P1 DINOV3 ALL DONE $(date -Iseconds)"
