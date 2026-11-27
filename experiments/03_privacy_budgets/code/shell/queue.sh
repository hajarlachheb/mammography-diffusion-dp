#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: d105fe4c585c4a6eebe0706d215b01e7720b9e9d466e1fb62bb144d6630b88e3
# Sequential single-GPU queue (one training process at a time). Touch logs/STOP to halt between runs.
set -u
source $MDP_WORKSPACE/analysis/midl_reviewer_controls_20261109/scripts/rc_common.sh
D=$PRIV/data
REAL="--data_path $FOLDERS/real_train --val_data_path $VAL"
RS="--data_path $FOLDERS/realsyn_train --val_data_path $VAL"
CP="--data_path $D/cperm_train --val_data_path $VAL"
SO="--data_path $D/synonly_train --val_data_path $VAL"
DP6="$DPFLAGS --epsilon 6"
run() { # ID SEED args
  [ -e $RC/logs/STOP ] && { echo "STOP file present; halting before $1" | tee -a $RC/logs/queue.log; exit 0; }
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU | tr -d ' ')" -lt 4000 ]; do sleep 120; done
  bash $RC/scripts/run_one.sh "$@" || echo "RUN_ERROR $1 rc=$?" | tee -a $RC/logs/queue.log
}
PHASE=${1:-B}
if [ "$PHASE" = B ]; then
for s in 42 43 44; do run CPERM_eps6_seed$s $s -- $CP --batch_size 128 $DP6; done
for s in 42 43 44; do run SYNONLY_NP_seed$s $s -- $SO --batch_size 128; done
for s in 42 43 44; do run SYNPRE_DPFT_eps6_seed$s $s -- $REAL --batch_size 128 $DP6 --pretrained_checkpoint $RUNS/SYNONLY_NP_seed$s/best_model.pth --finetune_head_strategy keep; done
for s in 42 43 44; do run A_INF_seed$s $s -- $REAL --batch_size 128; done
for s in 42 43 44; do run C_INF_seed$s $s -- $RS --batch_size 128; done
for s in 42 43 44; do run M1_INF_bs34_seed$s $s -- $REAL --batch_size 34; done
fi
if [ "$PHASE" = C ]; then
for s in 43 44; do run REPLAY_M1_bs34_seed$s $s -- $REAL --batch_size 34 $DP6; done
for s in 42 43 44; do run REPLAY_A_seed$s $s -- $REAL --batch_size 128 $DP6; done
for s in 42 43 44; do run REPLAY_C_seed$s $s -- $RS --batch_size 128 $DP6; done
for lr in 0.000003 0.00003; do for s in 42 43 44; do run M1_LR${lr}_bs34_seed$s $s -- $REAL --batch_size 34 $DP6 --lr_override $lr; done; done
for s in 42 43 44; do run SYNONLY_DP_eps6_seed$s $s -- $SO --batch_size 128 $DP6; done
for s in 42 43 44; do run M1_DIV124_bs34_seed$s $s -- $REAL --batch_size 34 $DP6 --divisor_override 124; done
fi
echo "QUEUE_PHASE_${PHASE}_FINISHED $(date -Iseconds)" | tee -a $RC/logs/queue.log
