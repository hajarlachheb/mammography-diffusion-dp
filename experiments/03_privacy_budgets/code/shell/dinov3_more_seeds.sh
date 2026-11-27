#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 819461ec412f96ea889cd7c59b5c1aa1f53b353346bd209d3946dc24b83d0d08
# Task 6 (DINOv3 part): seeds 45-51 for Real, Mixed, Real matched schedule, Mixed shuffled labels at eps 6, CPU.
# Uses the Task-5 trainer (regression-verified bit-identical to the original for the DP arms). Starts after Task 5.
set -u
T5=$MDP_RESULTS/paper_final/task5_dinov3_missing_arms; T6=$MDP_RESULTS/paper_final/task6_more_seeds
PY=$MDP_PYTHON; TR=$T5/scripts/dinov3_train_head_arms.py
R=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1; FEAT=$R/features/dinov3_vits16_lvd1689m_cls_features.pt
until grep -q -E "TASK5 ALL DONE|REGRESSION FAILED" $T5/logs/run_task5.log 2>/dev/null; do sleep 120; done
grep -q "REGRESSION FAILED" $T5/logs/run_task5.log && { echo "Task 5 regression failed; Task 6 DINOv3 not started"; exit 3; }
run() { ID=$1; shift; echo "=== $ID $(date -Iseconds)"; CUDA_VISIBLE_DEVICES="" $PY $TR --features $FEAT --out_dir $T6/dinov3_runs/$ID --threads 4 "$@" > $T6/logs/$ID.log 2>&1; echo "rc=$? $(date -Iseconds)"; }
for s in 45 46 47 48 49 50 51; do
  run DINOV3_real_vits16_mlp_head_dp_eps6_seed$s --arm real --epsilon 6 --seed $s --batch_size 128 --expect_n 1104
  run DINOV3_realsyn_vits16_mlp_head_dp_eps6_seed$s --arm realsyn --epsilon 6 --seed $s --batch_size 128 --expect_n 4104
  run DINOV3_M1_real_bs34_vits16_mlp_head_dp_eps6_seed$s --arm real --epsilon 6 --seed $s --batch_size 34 --expect_n 1104
  run DINOV3_CPERM_eps6_seed$s --arm cperm --epsilon 6 --seed $s --batch_size 128 --expect_n 4104
done
echo "TASK6 DINOV3 ALL DONE $(date -Iseconds)"
