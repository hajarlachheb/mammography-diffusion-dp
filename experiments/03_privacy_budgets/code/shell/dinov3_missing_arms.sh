#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 227582b6d74323a688e8482e605f327dc55013047c842cdebbeafa40717e9b5f
# Task 5 (approved 2026-11-11): DINOv3 arms not yet run, eps 6, seeds 42-44, CPU only.
set -u
T=$MDP_RESULTS/paper_final/task5_dinov3_missing_arms
PY=$MDP_PYTHON; TR=$T/scripts/dinov3_train_head_arms.py
R=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1; FEAT=$R/features/dinov3_vits16_lvd1689m_cls_features.pt
[ "$(sha256sum $FEAT | cut -d' ' -f1)" = "$(cat $R/features/FEATURES_SHA256)" ] || { echo "FEATURE MISMATCH"; exit 1; }
run() { ID=$1; shift; echo "=== $ID $(date -Iseconds)"; CUDA_VISIBLE_DEVICES="" $PY $TR --features $FEAT --out_dir $T/runs/$ID --threads 4 "$@" > $T/logs/$ID.log 2>&1; echo "rc=$? $(date -Iseconds)"; }
# regression check: patched trainer must reproduce the stored DINOv3 Real eps6 s42 run exactly
run REGRESSION_real_eps6_seed42 --arm real --epsilon 6 --seed 42 --batch_size 128 --expect_n 1104
$PY - <<P || { echo "REGRESSION FAILED - stopping Task 5"; exit 3; }
import json,sys
n=json.load(open('$T/runs/REGRESSION_real_eps6_seed42/test_metrics.json')); o=json.load(open('$R/runs/DINOV3_real_vits16_mlp_head_dp_eps6_seed42/test_metrics.json'))
ok=n['best_head_sha256']==o['best_head_sha256'] and n['selected_epoch_0based']==o['selected_epoch_0based']
print('REGRESSION best_head_sha equal:',ok); sys.exit(0 if ok else 1)
P
for s in 42 43 44; do run DINOV3_SYNONLY_NP_seed$s --arm synonly --no_dp --epsilon 6 --seed $s --batch_size 128 --expect_n 3000; done
for s in 42 43 44; do
  run DINOV3_CPERM_eps6_seed$s --arm cperm --epsilon 6 --seed $s --batch_size 128 --expect_n 4104
  run DINOV3_SYNONLY_DP_eps6_seed$s --arm synonly --epsilon 6 --seed $s --batch_size 128 --expect_n 3000
  run DINOV3_A_INF_seed$s --arm real --no_dp --epsilon 6 --seed $s --batch_size 128 --expect_n 1104
  run DINOV3_C_INF_seed$s --arm realsyn --no_dp --epsilon 6 --seed $s --batch_size 128 --expect_n 4104
  run DINOV3_SYNPRE_DPFT_eps6_seed$s --arm real --epsilon 6 --seed $s --batch_size 128 --expect_n 1104 --init_head $T/runs/DINOV3_SYNONLY_NP_seed$s/best_head.pth
done
echo "TASK5 ALL DONE $(date -Iseconds)"
