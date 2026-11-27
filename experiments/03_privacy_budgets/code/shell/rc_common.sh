# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 1a866e7b35bdb12e9088a57a84b6e2505533ab1a6a6d8cd40802c93c07fa0458
# Shared constants for reviewer-control launchers (sourced).
BASE=$MDP_WORKSPACE
RC=$BASE/analysis/midl_reviewer_controls_20261109
VENV=$MDP_PYTHON
TRAINER=$RC/scripts/train_classifier_rc.py
EVALUATOR=$BASE/src/evaluation/evaluate_classifier.py
FOLDERS=$MDP_DATA/clean_richard_stage1_v1
VAL=$MDP_DATA/cbis-ddsm/val
CBIS_TEST=$MDP_DATA/cbis-ddsm/test
BCDR_TEST=$MDP_DATA/bcdr/test
PRIV=$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109
RUNS=$PRIV/runs
GPU=${RC_GPU:-0}
# common recipe = accepted Stage1/M1 command minus data/bs/dp flags
COMMON="--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --learning_rate 0.00001 --weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32"
DPFLAGS="--enable_dp --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection"
