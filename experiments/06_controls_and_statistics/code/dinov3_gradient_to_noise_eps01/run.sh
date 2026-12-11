#!/bin/bash
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: ea6ac74345b61ebc91aee2b57bdfaabc15fac4c1848086de0907270fc768055e
# DINOv3 eps=0.1 gradient-to-noise logging: Real, Mixed, Shuffled labels, seeds 42-51, LR 1e-3.
# Trainer = paper trainer train_dino.py (sha 9db6acaa...) + logging-only diff (DINO_DIAG_LOGGING_ONLY.diff, no RNG use).
P=$MDP_PYTHON; S=$MDP_WORKSPACE/analysis/midl_supervisor_additions_20261120/scripts/train_dino_diag.py
F=$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt; D=$MDP_RESULTS/dinov3_grad_to_noise_eps01
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
one(){ arm=$1; s=$2; case $arm in real) n=1104; R=Real;; realsyn) n=4104; R=Mixed;; cperm) n=4104; R=Shuffled;; esac
  NAME=dino_${R}_eps0.1_lr0.001_seed$s
  $P $S --features $F --arm $arm --epsilon 0.1 --seed $s --out_dir $D/$NAME --epochs 300 --batch_size 128 --lr 0.001 --threads 4 --expect_n $n > $D/$NAME.log 2>&1; echo "$NAME rc=$?"; }
export -f one; export P S F D
if [ "$1" = gate ]; then one real 42; else
  for s in 42 43 44 45 46 47 48 49 50 51; do for a in real realsyn cperm; do [ "$a$s" = real42 ] || echo "$a $s"; done; done | xargs -P 10 -n 2 bash -c "one \$0 \$1"; echo ALL_DONE; fi
