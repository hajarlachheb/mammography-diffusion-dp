#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: e937f322c4eefe1aca33c0fd412f9faf3e6c2c55a8c20cf1ac5a4462eb92cef8
# eps-1 follow-up, lane B (CPU, optional): DINOv3 ViT-S/16 frozen-feature head, eps 1,
# Real / Real matched schedule (bs 34) / Mixed x lr {1e-4, 1e-3, 1e-2} x seeds 42-44 = 27 runs.
# Trainer: Task-5 dinov3_train_head_arms.py, unchanged (sha256 recorded; must equal the P1 trainer sha). lr via --lr, checked per run.
set -u
B=$MDP_RESULTS/paper_final/eps1_followup
PY=$MDP_PYTHON; TR=$MDP_RESULTS/paper_final/task5_dinov3_missing_arms/scripts/dinov3_train_head_arms.py
R=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1; FEAT=$R/features/dinov3_vits16_lvd1689m_cls_features.pt
sha256sum $TR > $B/logs/DINOV3_TRAINER_SHA256.txt
[ "$(cut -d' ' -f1 $B/logs/DINOV3_TRAINER_SHA256.txt)" = "$(cut -d' ' -f1 $MDP_RESULTS/paper_final/lr_tuning_extension/logs/DINOV3_TRAINER_SHA256.txt)" ] || { echo "TRAINER CHANGED vs P1"; exit 2; }
[ "$(sha256sum $FEAT | cut -d' ' -f1)" = "$(cat $R/features/FEATURES_SHA256)" ] || { echo "FEATURE MISMATCH"; exit 1; }
run() { ID=$1; LR=$2; shift 2; [ -f $B/dinov3_runs/$ID/test_metrics.json ] && { echo "skip $ID"; return 0; }
  echo "=== $ID $(date -Iseconds)"; CUDA_VISIBLE_DEVICES="" $PY $TR --features $FEAT --out_dir $B/dinov3_runs/$ID --threads 4 --lr $LR "$@" > $B/logs/$ID.log 2>&1; rc=$?
  $PY -c "import json,sys; a=json.load(open('$B/dinov3_runs/$ID/test_metrics.json'))['args']['lr']; ok=abs(a-$LR)<1e-15; print('LR_CHECK $ID requested $LR recorded',a,'OK' if ok else 'MISMATCH'); sys.exit(0 if ok else 1)" || { echo "LR MISMATCH $ID"; touch $B/STOP_DINOV3; }
  echo "rc=$rc $(date -Iseconds) $ID"; }
export -f run; export B PY TR FEAT
for lr in 1e-3 1e-2 1e-4; do for s in 42 43 44; do
  echo "DINOV3_real_eps1_lr${lr}_seed$s $lr --arm real --epsilon 1 --seed $s --batch_size 128 --expect_n 1104"
  echo "DINOV3_realsyn_eps1_lr${lr}_seed$s $lr --arm realsyn --epsilon 1 --seed $s --batch_size 128 --expect_n 4104"
  echo "DINOV3_M1_real_bs34_eps1_lr${lr}_seed$s $lr --arm real --epsilon 1 --seed $s --batch_size 34 --expect_n 1104"
done; done | xargs -P 4 -L 1 bash -c '[ -f $B/STOP_DINOV3 ] && exit 0; run "$@"' _
echo "LANE B DINOV3 eps1 ALL DONE $(date -Iseconds)"
