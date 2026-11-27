#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 3a4505b42d61a53d9fad0baa5d2b9ed8aba840863c56de92dd245dbbd637155f
# Lambda 0.20 extension, eps = 6: 3 synthetic runs (1,104 real + 276 CC-NET, bs128, q=1/11) + 3 matched real-only controls (bs101, q=1/11).
# Copied from the original ablation launcher; changed lines: subset folder, subset-manifest guard, results root, CONDS.
# Training/eval command lines are copied verbatim from run_clean_richard_stage1.sh / the M1 launcher (accepted, sha-pinned
# code). The ONLY per-run differences are --data_path, --batch_size, --experiment_id and the results root.
# Endpoints (lambda 0, lambda 0.7310, M1) are REUSED from the accepted runs, never retrained.
# ONE sequential GPU worker. Private outputs go to /home (the shared $MDP_DATA_ROOT disk has < 5 GB free).
# A failed run is quarantined and NOT retried with changed hyperparameters.
set -u
BASE=$MDP_WORKSPACE
VENV=$MDP_PYTHON
D1=$MDP_DATA/clean_richard_stage1_v1
DL=$MDP_DATA/midl_lambda_proportion_v1_ext
VAL=$MDP_DATA/cbis-ddsm/val
CBIS_TEST=$MDP_DATA/cbis-ddsm/test
BCDR_TEST=$MDP_DATA/bcdr/test
RESULTS=$MDP_PRIVATE/MIDL_LAMBDA_0P20_v1
GPU="${LAMBDA_GPU:?set LAMBDA_GPU}"
EPS=6
EXPECT_TRAIN=08152e2733a3f9970b084dc840c0e8ed3739baf4a5b53cce26888e5bbb25bfff
EXPECT_EVAL=1b427fcd784799e22fdc1da07a76278218414c5d8f312a20d242e48496eb5df8
EXPECT_MANIFEST=2bbf346b137b56adf89e0a772e4a15fe9825ff9287e173b92c660a780c1ecbf7
EXPECT_SUBSETS=d3a77e9557a4ccb5e1fbffb5481c27043f965898bca4bf45febe00ad32f0f36b
[ "$(sha256sum "$BASE/src/training/train_classifier.py" | cut -d' ' -f1)" = "$EXPECT_TRAIN" ] || { echo "ABORT: trainer changed"; exit 1; }
[ "$(sha256sum "$BASE/src/evaluation/evaluate_classifier.py" | cut -d' ' -f1)" = "$EXPECT_EVAL" ] || { echo "ABORT: evaluator changed"; exit 1; }
[ "$(sha256sum "$D1/manifest.csv" | cut -d' ' -f1)" = "$EXPECT_MANIFEST" ] || { echo "ABORT: Stage 1 manifest changed"; exit 1; }
[ "$(sha256sum "$BASE/analysis/midl_lambda_0p20_extension_v1/manifests_private_excluded/LAMBDA_0P20_SUBSET_MANIFEST_PRIVATE.csv" | cut -d' ' -f1)" = "$EXPECT_SUBSETS" ] || { echo "ABORT: subset manifest changed"; exit 1; }
cd "$BASE" || exit 1
for c in config/dp_config.yaml config/base_config.yaml; do [ -e "$c" ] && { echo "ABORT: $c exists and could override CLI DP settings"; exit 1; }; done
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' '; }
mkdir -p "$RESULTS"
# condition : data folder : batch size   (order: per seed, each synthetic run followed by its matched control)
CONDS="lam0p2000_syn:$DL/lam0p2000_train:128 lam0p2000_ctrlreal:$D1/real_train:101"
for seed in 42 43 44; do
  for spec in $CONDS; do
    IFS=: read -r COND DATA BS <<< "$spec"
    ID="LAMBDA_PROP_${COND}_bs${BS}_swin_refmlp_head_dp_eps${EPS}_seed${seed}"
    OUT="$RESULTS/$ID"; mkdir -p "$OUT"
    if ! mkdir "$OUT/.lock" 2>/dev/null; then echo "SKIP (locked): $ID"; continue; fi
    echo "gpu=$GPU pid=$$ $(date -Iseconds)" > "$OUT/.lock/owner"
    if [ -f "$OUT/test_metrics.json" ] || [ -f "$OUT/best_model.pth" ]; then echo "SKIP (exists): $ID"; continue; fi
    FREE_GB=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "$FREE_GB" -ge 10 ] || { echo "ABORT: /home < 10 GB free"; exit 1; }
    while [ "$(free_mb)" -lt 8000 ]; do echo "waiting for GPU memory ($(free_mb) MiB free) $(date -Iseconds)"; sleep 300; done
    echo "=== $ID start on GPU $GPU at $(date -Iseconds) (free $(free_mb) MiB)"
    CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$VENV" "$BASE/src/training/train_classifier.py" \
      --experiment_id "$ID" \
      --data_path "$DATA" --val_data_path "$VAL" \
      --output_dir "$OUT" \
      --model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 \
      --epochs 300 --batch_size "$BS" --learning_rate 0.00001 --weight_decay 0.00000001 \
      --optimizer adamw --label_smoothing 0.1 \
      --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning \
      --seed "$seed" --device cuda --num_workers 4 \
      --enable_dp --epsilon "$EPS" --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp \
      --max_physical_batch_size 32 --dp_require_epsilon_near_target_for_selection \
      > "$OUT/train_attempt1.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$OUT/best_model.pth" ]; then
      echo "!!! $ID FAILED rc=$rc -- quarantined, NOT retried"; mkdir -p "$OUT/FAILED_attempt1"
      for f in best_model.pth training_results.json logs train_attempt1.log; do [ -e "$OUT/$f" ] && mv "$OUT/$f" "$OUT/FAILED_attempt1/"; done
      echo "rc=$rc" > "$OUT/RUN_FAILED.txt"; continue
    fi
    while [ "$(free_mb)" -lt 3000 ]; do sleep 120; done
    CUDA_VISIBLE_DEVICES=$GPU "$VENV" "$BASE/src/evaluation/evaluate_classifier.py" \
      --checkpoint "$OUT/best_model.pth" --test_data_cbis "$CBIS_TEST" --test_data_bcdr "$BCDR_TEST" \
      --output_file "$OUT/test_metrics.json" --model swin_t --device cuda --batch_size 128 \
      --normalize_05 --positive_class both --save_predictions > "$OUT/eval.log" 2>&1
    echo "=== $ID done (eval rc=$?) at $(date -Iseconds)"
  done
done
echo "WORKER_FINISHED gpu=$GPU pid=$$ $(date -Iseconds)"
