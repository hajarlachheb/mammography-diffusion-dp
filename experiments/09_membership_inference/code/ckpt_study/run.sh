#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a4d98dea1fb20f20b1e34c58a8d387f8059eefc9155ee901fb011772af2235f0
cd $MDP_WORKSPACE/analysis/mia_20261209
xargs -P 24 -L 1 $MDP_PYTHON -W ignore scripts/ckpt_run.py $MDP_WORKSPACE/analysis/mia_20261209 < ckpt_study/jobs.txt >> ckpt_study/run.log 2>&1
echo ALL_DONE >> ckpt_study/run.log
