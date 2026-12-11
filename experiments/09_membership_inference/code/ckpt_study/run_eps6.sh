#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: db84a6bb45bae83a44ec9505dbe6809414801240546e7b90bf886b294205f9fc
cd $MDP_WORKSPACE/analysis/mia_20261209
xargs -P 32 -L 1 $MDP_PYTHON -W ignore scripts/ckpt_run.py $MDP_WORKSPACE/analysis/mia_20261209 < ckpt_study/jobs_eps6.txt >> ckpt_study/run.log 2>&1
echo EPS6_DONE >> ckpt_study/run.log
