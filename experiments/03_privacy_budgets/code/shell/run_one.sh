#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 7803aa60d2cc771f85288fd039cdd43a87c4b13d8c2a0546c82ed6fd18b4de67
# usage: run_one.sh RUN_ID SEED -- <extra trainer args>   (train + eval; never overwrites a finished run)
set -u
source $MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts/rc_common.sh
ID=$1; SEED=$2; shift 3
OUT=$RUNS/$ID; mkdir -p "$OUT"
if [ -f "$OUT/test_metrics.json" ]; then echo "SKIP finished $ID"; exit 0; fi
if [ -f "$OUT/best_model.pth" ]; then echo "ABORT partial $ID exists"; exit 3; fi
cd "$BASE" || exit 1
for c in config/dp_config.yaml config/base_config.yaml; do [ -e "$c" ] && { echo "ABORT $c exists"; exit 1; }; done
[ "$(df -BG --output=avail $HOME | tail -1 | tr -dc 0-9)" -lt 10 ] && { echo "ABORT /home <10G"; exit 2; }
echo "=== $ID seed=$SEED gpu=$GPU start $(date -Iseconds) args: $*" | tee -a $RC/logs/queue.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $RC/logs/queue.log
CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $VENV $TRAINER --experiment_id "$ID" --output_dir "$OUT" --seed "$SEED" $COMMON "$@" > "$OUT/train.log" 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -f "$OUT/best_model.pth" ]; then echo "!!! FAILED $ID rc=$rc $(date -Iseconds)" | tee -a $RC/logs/queue.log; exit 4; fi
CUDA_VISIBLE_DEVICES=$GPU $VENV $EVALUATOR --checkpoint "$OUT/best_model.pth" --test_data_cbis "$CBIS_TEST" --test_data_bcdr "$BCDR_TEST" \
  --output_file "$OUT/test_metrics.json" --model swin_t --device cuda --batch_size 128 --normalize_05 --positive_class both --save_predictions > "$OUT/eval.log" 2>&1
echo "=== $ID done eval_rc=$? $(date -Iseconds)" | tee -a $RC/logs/queue.log
