#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: b6fd0653810306075db586e9c80c98afa3d06cab0dbe616f718fb62c3ffbde58
"""
Run all MCGAN experiments: synthetic-only, pretrain+finetune (no DP), pretrain+finetune (with DP).

Uses Richard's MCGAN-generated images as the synthetic source and runs the same
experiment pipeline used for CCNET/SDXL, enabling direct comparison in Tables 2 & 3.

Experiment groups:
  Group A — Synthetic-Only (no DP): Train SwinT on MCGAN images, evaluate on real test sets
    A1. MCGAN Full Model
    A2. MCGAN Last 2 Layers

  Group B — Pretrain MCGAN → Finetune Real (no DP)
    B1. MCGAN-Pre + Real-FT Full Model
    B2. MCGAN-Pre + Real-FT Last 2 Layers

  Group C — Pretrain MCGAN → Finetune Real (with DP, ε=60/6/1)
    C1–C6: Full + Last 2 Layers × ε ∈ {60, 6, 1}

Total: 10 configs × 3 seeds = 30 runs (+ 1 shared pretrain stage)

Usage:
    # Run everything
    python3 run_mcgan_experiments.py

    # Run only synthetic-only experiments
    python3 run_mcgan_experiments.py --group A

    # Run only DP experiments (skip pretrain if checkpoint exists)
    python3 run_mcgan_experiments.py --group C --skip_pretrain

    # Run specific experiments by number
    python3 run_mcgan_experiments.py --experiments 1 2 5 6

    # Use a different GPU
    python3 run_mcgan_experiments.py --gpu 0
"""

import subprocess
import sys
import os
import json
import argparse
import time
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = Path("$MDP_WORKSPACE")
DATA_DIR = Path("$MDP_DATA")
RESULTS_DIR = Path("$MDP_LEGACY_RESULTS")

REAL_TRAIN_DATA = str(DATA_DIR / "cbis-ddsm" / "train")
REAL_TEST_CBIS = str(DATA_DIR / "cbis-ddsm" / "test")
REAL_TEST_BCDR = str(DATA_DIR / "bcdr" / "test")

SYN_MCGAN = str(DATA_DIR / "synthetic_mcgan")

SEEDS = [42, 123, 456]

COMMON_ARGS = {
    "model": "swin_t",
    "epochs": "300",
    "batch_size": "128",
    "learning_rate": "0.001",
    "weight_decay": "0.001",
    "dropout": "0.3",
    "early_stopping_patience": "20",
    "num_workers": "4",
}

# Match Richard's finetuning logic even without DP.
FINETUNE_NO_DP_ARGS = {
    "epochs": "300",
    "learning_rate": "0.00001",
    "weight_decay": "0.00000001",
    "dropout": "0.3",
    "label_smoothing": "0.1",
    "optimizer": "adamw",
}

FINETUNE_DP_ARGS = {
    "epochs": "300",
    "learning_rate": "0.00001",
    "weight_decay": "0.00000001",
    "dropout": "0.3",
    "label_smoothing": "0.1",
    "optimizer": "adamw",
}

DP_DELTA = 0.0001
DP_MAX_GRAD_NORM = 1.0
EPSILONS = [60, 6, 1]


# ============================================================================
# Build experiment table
# ============================================================================
def build_experiments():
    experiments = {}
    idx = 1

    # --- Group A: Synthetic-only (no DP) ---
    for mode in ["full", "lastlayer"]:
        freeze = (mode == "lastlayer")
        mode_label = "Last 2 Layers" if freeze else "Full"
        id_mode = "last2layers" if freeze else "full"
        key = f"A_syn_{mode}"
        experiments[key] = {
            "group": "A",
            "experiment_id": f"E3.1_mcgan_swin_{id_mode}_no_dp",
            "display_name": f"SwinT Syn-MCGAN ({mode_label})",
            "freeze_backbone": freeze,
            "pipeline": "synthetic_only",
            "num": idx,
        }
        idx += 1

    # --- Group B: Pretrain MCGAN → Finetune Real (no DP) ---
    for mode in ["full", "lastlayer"]:
        freeze = (mode == "lastlayer")
        mode_label = "Last 2 Layers" if freeze else "Full"
        id_mode = "last2layers" if freeze else "full"
        key = f"B_preft_{mode}"
        experiments[key] = {
            "group": "B",
            "experiment_id": f"E4_mcgan_pretrain_real_finetune_{id_mode}",
            "display_name": f"MCGAN-Pre + Real-FT ({mode_label})",
            "freeze_backbone": freeze,
            "pipeline": "pretrain_finetune_no_dp",
            "num": idx,
        }
        idx += 1

    # --- Group C: Pretrain MCGAN → Finetune Real (with DP) ---
    for mode in ["full", "lastlayer"]:
        for eps in EPSILONS:
            freeze = (mode == "lastlayer")
            mode_label = "Last 2 Layers" if freeze else "Full"
            id_mode = "last2layers" if freeze else "full"
            key = f"C_dp_{mode}_eps{eps}"
            experiments[key] = {
                "group": "C",
                "experiment_id": f"E5_mcgan_ft_{id_mode}_dp_eps{eps}",
                "display_name": f"MCGAN-Pre + Real-FT ({mode_label}, ε={eps})",
                "freeze_backbone": freeze,
                "pipeline": "pretrain_finetune_dp",
                "epsilon": eps,
                "delta": DP_DELTA,
                "max_grad_norm": DP_MAX_GRAD_NORM,
                "num": idx,
            }
            idx += 1

    return experiments


EXPERIMENTS = build_experiments()
NUM_TO_KEY = {str(v["num"]): k for k, v in EXPERIMENTS.items()}


# ============================================================================
# Helpers
# ============================================================================
def get_pretrain_dir():
    return RESULTS_DIR / "E4_mcgan_pretrain_on_synthetic"


def run_pretrain(gpu_id=0):
    pretrain_dir = get_pretrain_dir()

    if (pretrain_dir / "best_model.pth").exists():
        print(f"\n  Pretrained checkpoint already exists: {pretrain_dir / 'best_model.pth'}")
        print(f"  Skipping pretraining for MCGAN.")
        return pretrain_dir

    pretrain_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "training" / "train_classifier.py"),
        "--experiment_id", "E4_mcgan_pretrain",
        "--data_path", SYN_MCGAN,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--output_dir", str(pretrain_dir),
        "--model", COMMON_ARGS["model"],
        "--epochs", COMMON_ARGS["epochs"],
        "--batch_size", COMMON_ARGS["batch_size"],
        "--learning_rate", COMMON_ARGS["learning_rate"],
        "--weight_decay", COMMON_ARGS["weight_decay"],
        "--dropout", COMMON_ARGS["dropout"],
        "--early_stopping_patience", COMMON_ARGS["early_stopping_patience"],
        "--seed", "42",
        "--use_scheduler",
        "--pretrained",
        "--no_dp",
        "--device", "cuda",
        "--num_workers", COMMON_ARGS["num_workers"],
    ]

    print(f"\n  [Pretrain] Pretraining SwinT on MCGAN synthetic data...")
    print(f"  CMD: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  ERROR: Pretraining on MCGAN failed!")
        sys.exit(1)
    print(f"  [Pretrain] Pretraining on MCGAN completed!")
    return pretrain_dir


def run_synthetic_only(exp_config, seed, gpu_id=0):
    """Group A: Train directly on MCGAN synthetic data (no pretraining stage)."""
    experiment_id = f"{exp_config['experiment_id']}_seed{seed}"
    freeze = exp_config["freeze_backbone"]
    output_dir = RESULTS_DIR / experiment_id
    mode_str = "LAST 2 LAYERS" if freeze else "FULL MODEL"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "training" / "train_classifier.py"),
        "--experiment_id", experiment_id,
        "--data_path", SYN_MCGAN,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--output_dir", str(output_dir),
        "--model", COMMON_ARGS["model"],
        "--epochs", COMMON_ARGS["epochs"],
        "--batch_size", COMMON_ARGS["batch_size"],
        "--learning_rate", COMMON_ARGS["learning_rate"],
        "--weight_decay", COMMON_ARGS["weight_decay"],
        "--dropout", COMMON_ARGS["dropout"],
        "--early_stopping_patience", COMMON_ARGS["early_stopping_patience"],
        "--seed", str(seed),
        "--use_scheduler",
        "--pretrained",
        "--no_dp",
        "--device", "cuda",
        "--num_workers", COMMON_ARGS["num_workers"],
    ]
    if freeze:
        cmd.extend(["--freeze_backbone", "--unfreeze_last_n", "2"])

    print(f"\n  [Train] Training SwinT on MCGAN synthetic ({mode_str}, seed={seed})...")
    print(f"  CMD: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  ERROR: Training failed for {experiment_id}")
        sys.exit(1)
    print(f"  [Train] Training completed!")
    return output_dir


def run_finetune_no_dp(exp_config, pretrain_dir, seed, gpu_id=0):
    """Group B: Finetune pretrained MCGAN model on real data without DP."""
    experiment_id = f"{exp_config['experiment_id']}_seed{seed}"
    freeze = exp_config["freeze_backbone"]
    output_dir = RESULTS_DIR / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_str = "LAST 2 LAYERS" if freeze else "FULL MODEL"

    pretrained_ckpt = pretrain_dir / "best_model.pth"
    if not pretrained_ckpt.exists():
        print(f"  ERROR: Pretrained checkpoint not found: {pretrained_ckpt}")
        sys.exit(1)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "training" / "train_classifier.py"),
        "--experiment_id", experiment_id,
        "--data_path", REAL_TRAIN_DATA,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--output_dir", str(output_dir),
        "--model", COMMON_ARGS["model"],
        "--epochs", FINETUNE_NO_DP_ARGS["epochs"],
        "--batch_size", COMMON_ARGS["batch_size"],
        "--learning_rate", FINETUNE_NO_DP_ARGS["learning_rate"],
        "--weight_decay", FINETUNE_NO_DP_ARGS["weight_decay"],
        "--optimizer", FINETUNE_NO_DP_ARGS["optimizer"],
        "--label_smoothing", FINETUNE_NO_DP_ARGS["label_smoothing"],
        "--dropout", FINETUNE_NO_DP_ARGS["dropout"],
        "--seed", str(seed),
        "--use_scheduler",
        "--pretrained_checkpoint", str(pretrained_ckpt),
        "--no_dp",
        "--device", "cuda",
        "--num_workers", COMMON_ARGS["num_workers"],
        "--simple_augmentation",
        "--normalize_05",
        "--select_by_auprc",
        "--no_early_stopping",
        "--richard_finetuning",
    ]
    if freeze:
        cmd.extend(["--freeze_backbone", "--unfreeze_last_n", "2"])

    print(f"\n  [Finetune] Finetuning on real data, no DP ({mode_str}, seed={seed})...")
    print(f"  Pretrained checkpoint: {pretrained_ckpt}")
    print(f"  CMD: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  ERROR: Finetuning failed for {experiment_id}")
        sys.exit(1)
    print(f"  [Finetune] Finetuning completed!")
    return output_dir


def run_finetune_dp(exp_config, pretrain_dir, seed, gpu_id=0):
    """Group C: Finetune pretrained MCGAN model on real data with DP-SGD."""
    experiment_id = f"{exp_config['experiment_id']}_seed{seed}"
    freeze = exp_config["freeze_backbone"]
    epsilon = exp_config["epsilon"]
    delta = exp_config["delta"]
    max_grad_norm = exp_config["max_grad_norm"]
    output_dir = RESULTS_DIR / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_str = "LAST 2 LAYERS" if freeze else "FULL MODEL"

    pretrained_ckpt = pretrain_dir / "best_model.pth"
    if not pretrained_ckpt.exists():
        print(f"  ERROR: Pretrained checkpoint not found: {pretrained_ckpt}")
        sys.exit(1)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "training" / "train_classifier.py"),
        "--experiment_id", experiment_id,
        "--data_path", REAL_TRAIN_DATA,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--output_dir", str(output_dir),
        "--model", COMMON_ARGS["model"],
        "--epochs", FINETUNE_DP_ARGS["epochs"],
        "--batch_size", COMMON_ARGS["batch_size"],
        "--learning_rate", FINETUNE_DP_ARGS["learning_rate"],
        "--weight_decay", FINETUNE_DP_ARGS["weight_decay"],
        "--optimizer", FINETUNE_DP_ARGS["optimizer"],
        "--label_smoothing", FINETUNE_DP_ARGS["label_smoothing"],
        "--dropout", FINETUNE_DP_ARGS["dropout"],
        "--seed", str(seed),
        "--use_scheduler",
        "--pretrained_checkpoint", str(pretrained_ckpt),
        "--enable_dp",
        "--epsilon", str(epsilon),
        "--delta", str(delta),
        "--max_grad_norm", str(max_grad_norm),
        "--device", "cuda",
        "--num_workers", COMMON_ARGS["num_workers"],
        "--simple_augmentation",
        "--normalize_05",
        "--select_by_auprc",
        "--no_early_stopping",
        "--richard_finetuning",
    ]
    if freeze:
        cmd.extend(["--freeze_backbone", "--unfreeze_last_n", "2"])

    print(f"\n  [Finetune-DP] Finetuning on real data WITH DP ({mode_str}, ε={epsilon}, seed={seed})...")
    print(f"  Pretrained checkpoint: {pretrained_ckpt}")
    print(f"  Matching Richard's setup: simple augment, norm(0.5,0.5), select by AUPRC, no early stopping")
    print(f"  Hyperparams: lr={FINETUNE_DP_ARGS['learning_rate']}, wd={FINETUNE_DP_ARGS['weight_decay']}, "
          f"label_smoothing={FINETUNE_DP_ARGS['label_smoothing']}, optimizer={FINETUNE_DP_ARGS['optimizer']}")
    print(f"  DP: ε={epsilon}, δ={delta}, max_grad_norm={max_grad_norm}")
    print(f"  CMD: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  ERROR: DP finetuning failed for {experiment_id}")
        sys.exit(1)
    print(f"  [Finetune-DP] DP finetuning completed!")
    return output_dir


def run_evaluate(exp_config, output_dir, seed, gpu_id=0, use_normalize_05=False):
    experiment_id = f"{exp_config['experiment_id']}_seed{seed}"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "evaluation" / "evaluate_classifier.py"),
        "--checkpoint", str(output_dir / "best_model.pth"),
        "--test_data_cbis", REAL_TEST_CBIS,
        "--test_data_bcdr", REAL_TEST_BCDR,
        "--output_file", str(output_dir / "test_metrics.json"),
        "--model", COMMON_ARGS["model"],
        "--device", "cuda",
        "--batch_size", COMMON_ARGS["batch_size"],
    ]
    if use_normalize_05:
        cmd.append("--normalize_05")

    print(f"\n  [Eval] Evaluating on CBIS-DDSM and BCDR test sets (seed={seed})...")
    result = subprocess.run(cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  ERROR: Evaluation failed for {experiment_id}")
        sys.exit(1)
    print(f"  [Eval] Evaluation completed!")

    metrics_file = output_dir / "test_metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics = json.load(f)
        print(f"\n  Results for {exp_config['display_name']} (seed={seed}):")
        if "datasets" in metrics:
            for ds_name, ds_metrics in metrics["datasets"].items():
                auroc = ds_metrics.get("auc_roc", ds_metrics.get("auroc", "N/A"))
                auprc = ds_metrics.get("auc_prc", ds_metrics.get("auprc", "N/A"))
                print(f"    {ds_name}: AUROC={auroc}, AUPRC={auprc}")
        else:
            auroc = metrics.get("auc_roc", metrics.get("auroc", "N/A"))
            auprc = metrics.get("auc_prc", metrics.get("auprc", "N/A"))
            print(f"    AUROC={auroc}, AUPRC={auprc}")


def run_fid_frd(syn_data_path, output_dir, gpu_id=0):
    """Calculate FID and FRD between synthetic and real training data."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    fid_cmd = [
        sys.executable,
        str(BASE_DIR / "src" / "evaluation" / "calculate_fid_frd.py"),
        "--real_data", REAL_TRAIN_DATA,
        "--synthetic_data", syn_data_path,
        "--output_file", str(output_dir / "fid_frd_metrics.json"),
        "--device", "cuda",
        "--batch_size", "50",
    ]

    print(f"\n  [FID/FRD] Calculating FID and FRD...")
    result = subprocess.run(fid_cmd, capture_output=False, env=env)
    if result.returncode != 0:
        print(f"  WARNING: FID/FRD calculation failed (can compute later)")
        return

    print(f"  [FID/FRD] Calculation completed!")

    test_metrics_path = output_dir / "test_metrics.json"
    fid_frd_path = output_dir / "fid_frd_metrics.json"
    if test_metrics_path.exists() and fid_frd_path.exists():
        with open(test_metrics_path, "r") as f:
            test_metrics = json.load(f)
        with open(fid_frd_path, "r") as f:
            fid_frd = json.load(f)

        if "datasets" in test_metrics:
            for dataset_name in test_metrics["datasets"]:
                test_metrics["datasets"][dataset_name]["fid"] = fid_frd.get("fid")
                test_metrics["datasets"][dataset_name]["frd"] = fid_frd.get("frd")
        else:
            test_metrics["fid"] = fid_frd.get("fid")
            test_metrics["frd"] = fid_frd.get("frd")

        test_metrics["fid_metrics"] = fid_frd

        with open(test_metrics_path, "w") as f:
            json.dump(test_metrics, f, indent=2)
        print(f"  FID/FRD merged into test_metrics.json")


def run_experiment(exp_config, gpu_id=0, skip_pretrain=False):
    pipeline = exp_config["pipeline"]
    display_name = exp_config["display_name"]
    freeze = exp_config["freeze_backbone"]
    mode_str = "Last 2 Layers" if freeze else "Full Model"

    print(f"\n{'#' * 70}")
    print(f"  {display_name}")
    print(f"  Pipeline: {pipeline} | Mode: {mode_str}")
    if pipeline == "pretrain_finetune_dp":
        print(f"  DP: ε={exp_config['epsilon']}, δ={exp_config['delta']}")
    print(f"  Seeds: {SEEDS}")
    print(f"{'#' * 70}")

    needs_pretrain = pipeline in ("pretrain_finetune_no_dp", "pretrain_finetune_dp")
    pretrain_dir = None

    if needs_pretrain:
        pretrain_dir = get_pretrain_dir()
        if skip_pretrain and (pretrain_dir / "best_model.pth").exists():
            print(f"\n  Skipping pretraining (--skip_pretrain). Using: {pretrain_dir / 'best_model.pth'}")
        else:
            pretrain_dir = run_pretrain(gpu_id=gpu_id)

    for seed in SEEDS:
        print(f"\n  --- Seed {seed} ---")

        if pipeline == "synthetic_only":
            output_dir = run_synthetic_only(exp_config, seed, gpu_id=gpu_id)
            run_evaluate(exp_config, output_dir, seed, gpu_id=gpu_id)
            run_fid_frd(SYN_MCGAN, output_dir, gpu_id=gpu_id)

        elif pipeline == "pretrain_finetune_no_dp":
            output_dir = run_finetune_no_dp(exp_config, pretrain_dir, seed, gpu_id=gpu_id)
            run_evaluate(exp_config, output_dir, seed, gpu_id=gpu_id)

        elif pipeline == "pretrain_finetune_dp":
            output_dir = run_finetune_dp(exp_config, pretrain_dir, seed, gpu_id=gpu_id)
            run_evaluate(exp_config, output_dir, seed, gpu_id=gpu_id, use_normalize_05=True)

    print(f"\n  {display_name} COMPLETED (all {len(SEEDS)} seeds)!")


# ============================================================================
# Main
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run all MCGAN experiments: synthetic-only, pretrain+FT (no DP), pretrain+FT (with DP)"
    )
    parser.add_argument(
        "--group",
        choices=["A", "B", "C"],
        default=None,
        help="Run only experiments in this group: A=synthetic-only, B=pretrain+FT no DP, C=pretrain+FT with DP",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help=(
            f"Which experiments to run by number (1-{len(EXPERIMENTS)}) or key. "
            "Default: run all."
        ),
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID (default: 0)")
    parser.add_argument(
        "--skip_pretrain",
        action="store_true",
        help="Skip pretraining stage (reuse existing pretrained checkpoint)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    gpu_id = args.gpu

    if args.experiments is not None:
        exp_keys = []
        for item in args.experiments:
            if item in NUM_TO_KEY:
                exp_keys.append(NUM_TO_KEY[item])
            elif item in EXPERIMENTS:
                exp_keys.append(item)
            else:
                print(f"ERROR: Unknown experiment '{item}'")
                print(f"  Valid keys: {', '.join(EXPERIMENTS.keys())}")
                print(f"  Valid numbers: 1-{len(EXPERIMENTS)}")
                sys.exit(1)
    elif args.group is not None:
        exp_keys = [k for k, v in EXPERIMENTS.items() if v["group"] == args.group]
    else:
        exp_keys = list(EXPERIMENTS.keys())

    print("=" * 70)
    print("  MCGAN EXPERIMENTS")
    print("  Using Richard's MCGAN synthetic images for all experiment types")
    print(f"  Batch size: {COMMON_ARGS['batch_size']}, Seeds: {SEEDS}")
    print("=" * 70)
    print(f"\n  GPU: {gpu_id}")
    print(f"  Skip pretraining: {args.skip_pretrain}")
    print(f"  MCGAN data: {SYN_MCGAN}")
    print(f"\n  Experiments to run ({len(exp_keys)} configs × {len(SEEDS)} seeds):")

    for i, key in enumerate(exp_keys, 1):
        cfg = EXPERIMENTS[key]
        mode = "L2" if cfg["freeze_backbone"] else "Full"
        group = cfg["group"]
        eps_str = f"ε={cfg['epsilon']}" if "epsilon" in cfg else "no DP"
        print(f"    {i:2d}. [{cfg['num']:2d}] Group {group} | {mode:4s} | {eps_str:7s} | {cfg['display_name']}")
    print()

    total_start = time.time()

    for i, key in enumerate(exp_keys, 1):
        cfg = EXPERIMENTS[key]
        print(f"\n{'*' * 70}")
        print(f"  [{i}/{len(exp_keys)}] Starting: {cfg['display_name']}")
        print(f"{'*' * 70}")

        exp_start = time.time()
        run_experiment(cfg, gpu_id=gpu_id, skip_pretrain=args.skip_pretrain)
        exp_elapsed = time.time() - exp_start
        print(f"  [{i}/{len(exp_keys)}] Finished in {exp_elapsed / 60:.1f} minutes")

    total_elapsed = time.time() - total_start

    print(f"\n{'=' * 70}")
    print(f"  ALL MCGAN EXPERIMENTS COMPLETED!")
    print(f"  Total time: {total_elapsed / 60:.1f} minutes ({total_elapsed / 3600:.1f} hours)")
    print(f"{'=' * 70}")

    print(f"\n  Pretrained checkpoint: {get_pretrain_dir()}")
    print(f"\nResults locations (per seed):")
    for key in exp_keys:
        cfg = EXPERIMENTS[key]
        mode = "L2" if cfg["freeze_backbone"] else "Full"
        eid = cfg['experiment_id']
        eps_str = f"ε={cfg['epsilon']}" if "epsilon" in cfg else "no DP"
        for seed in SEEDS:
            print(f"  Group {cfg['group']} | {mode:4s} | {eps_str:7s} | seed={seed}: {RESULTS_DIR / f'{eid}_seed{seed}'}")

    print(f"\n  Full experiment matrix:")
    header = f"  {'#':>3} | {'Group':5s} | {'Pipeline':25s} | {'Mode':14s} | {'ε':>4} | Experiment ID"
    print(header)
    print(f"  {'-' * len(header)}")
    for key in EXPERIMENTS:
        cfg = EXPERIMENTS[key]
        mode = "Last 2 Layers" if cfg["freeze_backbone"] else "Full Model"
        eps_str = str(cfg.get("epsilon", "—"))
        pipeline_names = {
            "synthetic_only": "Syn-Only (no DP)",
            "pretrain_finetune_no_dp": "Pre-MCGAN + FT-Real",
            "pretrain_finetune_dp": "Pre-MCGAN + FT-Real + DP",
        }
        print(f"  {cfg['num']:3d} | {cfg['group']:5s} | {pipeline_names[cfg['pipeline']]:25s} | "
              f"{mode:14s} | {eps_str:>4} | {cfg['experiment_id']}")


if __name__ == "__main__":
    main()
