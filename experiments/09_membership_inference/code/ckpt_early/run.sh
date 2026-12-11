#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 32bd16bc598df806c5c1ea1f6be3e77aac54d75d9102ef91765c7c60b7848645
cd $MDP_WORKSPACE/analysis/mia_20261209
export CKPT_DIR=ckpt_early CKPT_SAVE=1,2,3,4,5
xargs -P 10 -L 1 $MDP_PYTHON -W ignore scripts/ckpt_run.py $MDP_WORKSPACE/analysis/mia_20261209 < ckpt_early/jobs.txt >> ckpt_early/run.log 2>&1
echo EARLY_DONE >> ckpt_early/run.log
