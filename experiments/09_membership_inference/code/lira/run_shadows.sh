#!/bin/sh
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 8b734a1280174405a754886e1d9e56720db31c1c4cec5f7d1ff52bb9391dd8b6
cd $MDP_WORKSPACE/analysis/mia_20261209
xargs -P 24 -L 1 sh -c 'CUDA_VISIBLE_DEVICES= $MDP_PYTHON scripts/lira_shadow.py $MDP_WORKSPACE/analysis/mia_20261209/lira $MDP_WORKSPACE/analysis/mia_20261209/lira/shadows $0 $1 $2 $3 >> $MDP_WORKSPACE/analysis/mia_20261209/lira/shadows.log 2>&1' < $MDP_WORKSPACE/analysis/mia_20261209/lira/jobs.txt
echo ALL_DONE >> $MDP_WORKSPACE/analysis/mia_20261209/lira/shadows.log
