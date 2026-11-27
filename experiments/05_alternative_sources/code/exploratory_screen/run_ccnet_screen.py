#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 5a085615ec68fdd1c71808b6b994bcb2e69f47af9c80ff03c91ae88805efbaca
"""
Run Richard/mammo_dp-style classifier experiments consistently.

This runner exists because the older experiment scripts mixed protocols:
synthetic pretraining used the default ImageNet-normalized/heavy-augmentation
classifier recipe, while real fine-tuning used Richard's 0.5 normalization and
simple flips. That makes pretrain -> fine-tune comparisons unfair.

The recipe used here for every classifier stage is:
  - Swin-T, ImageNet init unless a synthetic-pretrained checkpoint is loaded
  - Normalize(mean=0.5, std=0.5)
  - RandomHorizontalFlip + RandomVerticalFlip for training
  - AdamW, lr=1e-5, weight_decay=1e-8
  - label_smoothing=0.1
  - checkpoint selection by benign AUPRC
  - no early stopping, no scheduler, 300 epochs
  - evaluation reports both malignant-positive and benign-positive metrics

Examples:
  python3 run_richard_reproduction_experiments.py --sources ccnet sdxl mcgan --pipelines pretrain ft-nodp ft-dp --modes head --gpu 1
  python3 run_richard_reproduction_experiments.py --sources all --pipelines syn-only pretrain ft-nodp ft-dp --modes head full l2 --gpu 1
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


BASE_DIR = Path("$MDP_WORKSPACE")
DATA_DIR = Path("$MDP_DATA")
RESULTS_DIR = Path("$MDP_LEGACY_RESULTS")

REAL_TRAIN_DATA = DATA_DIR / "cbis-ddsm" / "train"
REAL_TEST_CBIS = DATA_DIR / "cbis-ddsm" / "test"
REAL_TEST_BCDR = DATA_DIR / "bcdr" / "test"

SEEDS = [42, 123, 456]
EPSILONS = [60, 6, 1]
DP_DELTA = 0.0001
DP_MAX_GRAD_NORM = 1.0

COMMON = {
    "model": "swin_t",
    "epochs": "300",
    "batch_size": "128",
    "learning_rate": "0.00001",
    "weight_decay": "0.00000001",
    "dropout": "0.3",
    "label_smoothing": "0.1",
    "optimizer": "adamw",
    "num_workers": "4",
}

SOURCES = {
    "ccnet": {
        "label": "CCNET",
        "path": DATA_DIR / "synthetic_ldm_ccnet",
    },
    "sdxl": {
        "label": "SDXL",
        "path": DATA_DIR / "synthetic_ldm_sdxl",
    },
    "mcgan": {
        "label": "MCGAN",
        "path": DATA_DIR / "synthetic_mcgan",
    },
    "pixart": {
        "label": "PixArt",
        "path": DATA_DIR / "synthetic_ldm_pixart_corrected",
    },
    "medfusion": {
        "label": "MedFusion",
        "path": DATA_DIR / "synthetic_ldm_medfusion",
    },
    "smart_mcgan_ccnet": {
        "label": "SmartMCGAN_CCNET",
        "path": DATA_DIR / "synthetic_smart_mcgan_ccnet",
    },
    "mixed_thirds": {
        "label": "MixedThirds",
        "path": DATA_DIR / "synthetic_mixed_thirds",
    },
    "smart_mixed": {
        "label": "SmartMixed",
        "path": DATA_DIR / "synthetic_smart_mixed",
    },
}

MODE_LABELS = {
    "full": "Full",
    "l2": "Last 2 Layers",
    "head": "Head Only",
}


def richard_training_args():
    return [
        "--optimizer", COMMON["optimizer"],
        "--label_smoothing", COMMON["label_smoothing"],
        "--simple_augmentation",
        "--normalize_05",
        "--select_by_auprc",
        "--no_early_stopping",
        "--richard_finetuning",
    ]


def mode_args(mode):
    if mode == "full":
        return []
    if mode == "l2":
        return ["--freeze_backbone", "--unfreeze_last_n", "2"]
    if mode == "head":
        return ["--freeze_backbone", "--unfreeze_last_n", "1"]
    raise ValueError(f"Unknown mode: {mode}")


def pretrain_dir(source_key, tag):
    return RESULTS_DIR / f"E4_{source_key}_pretrain_on_synthetic_{tag}"


def experiment_dir(pipeline, source_key, mode, tag, seed, epsilon=None):
    if pipeline == "syn-only":
        return RESULTS_DIR / f"E3.1_{source_key}_swin_{mode}_no_dp_{tag}_seed{seed}"
    if pipeline == "ft-nodp":
        return RESULTS_DIR / f"E4_{source_key}_pretrain_real_finetune_{mode}_{tag}_seed{seed}"
    if pipeline == "ft-dp":
        return RESULTS_DIR / f"E5_{source_key}_ft_{mode}_dp_eps{epsilon}_{tag}_seed{seed}"
    if pipeline == "real-nodp":
        return RESULTS_DIR / f"E1.1_cbis_swin_{mode}_no_dp_{tag}_seed{seed}"
    if pipeline == "real-dp":
        return RESULTS_DIR / f"E2_cbis_swin_{mode}_dp_eps{epsilon}_{tag}_seed{seed}"
    raise ValueError(f"Unknown pipeline: {pipeline}")


def run(cmd, gpu_id, description):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"\n{'=' * 80}")
    print(description)
    print(f"{'=' * 80}")
    print("CMD:", " ".join(str(x) for x in cmd), "\n")

    result = subprocess.run([str(x) for x in cmd], env=env, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: failed with return code {result.returncode}: {description}")
        sys.exit(result.returncode)


def base_train_cmd(experiment_id, data_path, output_dir, seed):
    return [
        sys.executable,
        BASE_DIR / "src" / "training" / "train_classifier.py",
        "--experiment_id", experiment_id,
        "--data_path", data_path,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--output_dir", output_dir,
        "--model", COMMON["model"],
        "--epochs", COMMON["epochs"],
        "--batch_size", COMMON["batch_size"],
        "--learning_rate", COMMON["learning_rate"],
        "--weight_decay", COMMON["weight_decay"],
        "--dropout", COMMON["dropout"],
        "--seed", str(seed),
        "--pretrained",
        "--device", "cuda",
        "--num_workers", COMMON["num_workers"],
        *richard_training_args(),
    ]


def train_synthetic_only(source_key, source, mode, seed, gpu_id, tag, force):
    out_dir = experiment_dir("syn-only", source_key, mode, tag, seed)
    if not force and (out_dir / "best_model.pth").exists():
        print(f"  SKIP existing synthetic-only checkpoint: {out_dir / 'best_model.pth'}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = base_train_cmd(
        f"E3.1_{source_key}_swin_{mode}_no_dp_{tag}_seed{seed}",
        source["path"],
        out_dir,
        seed,
    )
    cmd.extend(["--no_dp", *mode_args(mode)])
    run(cmd, gpu_id, f"Synthetic-only {source['label']} | {MODE_LABELS[mode]} | seed={seed}")
    return out_dir


def train_pretrain(source_key, source, gpu_id, tag, force):
    out_dir = pretrain_dir(source_key, tag)
    if not force and (out_dir / "best_model.pth").exists():
        print(f"  SKIP existing pretrain checkpoint: {out_dir / 'best_model.pth'}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = base_train_cmd(
        f"E4_{source_key}_pretrain_{tag}",
        source["path"],
        out_dir,
        42,
    )
    cmd.extend(["--no_dp"])
    run(cmd, gpu_id, f"Pretrain {source['label']} synthetic checkpoint | Richard protocol")
    return out_dir


def add_dp_args(cmd, args, epsilon):
    cmd.extend([
        "--enable_dp",
        "--epsilon", str(epsilon),
        "--delta", str(args.dp_delta),
        "--max_grad_norm", str(args.max_grad_norm),
        "--dp_accountant", args.dp_accountant,
        "--max_physical_batch_size", str(args.max_physical_batch_size),
        "--dp_require_epsilon_near_target_for_selection",
    ])
    if args.noise_multiplier is not None:
        cmd.extend(["--noise_multiplier", str(args.noise_multiplier)])


def train_real_only(mode, seed, gpu_id, tag, force, dp_args, dp=False, epsilon=None):
    pipeline = "real-dp" if dp else "real-nodp"
    out_dir = experiment_dir(pipeline, "real", mode, tag, seed, epsilon)
    if not force and (out_dir / "best_model.pth").exists():
        print(f"  SKIP existing real-only checkpoint: {out_dir / 'best_model.pth'}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    experiment_id = out_dir.name
    cmd = base_train_cmd(experiment_id, REAL_TRAIN_DATA, out_dir, seed)
    cmd.extend(mode_args(mode))
    if dp:
        add_dp_args(cmd, dp_args, epsilon)
    else:
        cmd.append("--no_dp")

    desc = f"Real-only {'DP eps=' + str(epsilon) if dp else 'no-DP'} | {MODE_LABELS[mode]} | seed={seed}"
    run(cmd, gpu_id, desc)
    return out_dir


def finetune(source_key, source, mode, seed, gpu_id, tag, force, dp_args, dp=False, epsilon=None):
    pipeline = "ft-dp" if dp else "ft-nodp"
    out_dir = experiment_dir(pipeline, source_key, mode, tag, seed, epsilon)
    if not force and (out_dir / "best_model.pth").exists():
        print(f"  SKIP existing fine-tuned checkpoint: {out_dir / 'best_model.pth'}")
        return out_dir

    ckpt = pretrain_dir(source_key, tag) / "best_model.pth"
    if not ckpt.exists():
        print(f"ERROR: missing pretrain checkpoint for {source_key}: {ckpt}")
        print("Run with --pipelines pretrain first, or omit --skip_pretrain.")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    experiment_id = out_dir.name
    cmd = base_train_cmd(experiment_id, REAL_TRAIN_DATA, out_dir, seed)
    cmd.extend([
        "--pretrained_checkpoint", ckpt,
        "--finetune_head_strategy", "keep",
        *mode_args(mode),
    ])
    if dp:
        add_dp_args(cmd, dp_args, epsilon)
    else:
        cmd.append("--no_dp")

    desc = (
        f"{source['label']}-pretrain -> real fine-tune "
        f"{'DP eps=' + str(epsilon) if dp else 'no-DP'} | {MODE_LABELS[mode]} | seed={seed}"
    )
    run(cmd, gpu_id, desc)
    return out_dir


def evaluate(out_dir, gpu_id, eucan_test_data=None):
    ckpt = out_dir / "best_model.pth"
    if not ckpt.exists():
        print(f"ERROR: cannot evaluate; checkpoint missing: {ckpt}")
        sys.exit(1)

    cmd = [
        sys.executable,
        BASE_DIR / "src" / "evaluation" / "evaluate_classifier.py",
        "--checkpoint", ckpt,
        "--test_data_cbis", REAL_TEST_CBIS,
        "--test_data_bcdr", REAL_TEST_BCDR,
        "--output_file", out_dir / "test_metrics.json",
        "--model", COMMON["model"],
        "--device", "cuda",
        "--batch_size", COMMON["batch_size"],
        "--normalize_05",
        "--positive_class", "both",
    ]
    dataset_names = ["CBIS-DDSM", "BCDR"]
    if eucan_test_data is not None:
        if not eucan_test_data.exists():
            print(f"ERROR: EUCanImage test directory does not exist: {eucan_test_data}")
            sys.exit(1)
        cmd.extend(["--test_data_eucan", eucan_test_data])
        dataset_names.append("EUCanImage")
    run(cmd, gpu_id, f"Evaluate {out_dir.name} on {' + '.join(dataset_names)}")
    print_metric_summary(out_dir)


def print_metric_summary(out_dir):
    metrics_path = out_dir / "test_metrics.json"
    if not metrics_path.exists():
        return
    with open(metrics_path) as f:
        metrics = json.load(f)
    print(f"\n  Summary: {out_dir}")
    for ds_name, ds_metrics in metrics.get("datasets", {}).items():
        if "benign" in ds_metrics and "malignant" in ds_metrics:
            benign = ds_metrics["benign"]
            malignant = ds_metrics["malignant"]
            print(
                f"    {ds_name}: AUROC={benign.get('auc_roc')}, "
                f"benign AUPRC={benign.get('auc_prc')}, "
                f"malignant AUPRC={malignant.get('auc_prc')}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Run Richard-style reproduction experiments.")
    parser.add_argument("--sources", nargs="+", default=["ccnet", "sdxl", "mcgan"],
                        help="Synthetic sources or 'all'.")
    parser.add_argument("--pipelines", nargs="+", default=["pretrain", "ft-nodp", "ft-dp"],
                        choices=["syn-only", "pretrain", "ft-nodp", "ft-dp", "real-nodp", "real-dp"],
                        help="Pipelines to run.")
    parser.add_argument("--modes", nargs="+", default=["head"],
                        choices=["head", "l2", "full"],
                        help="Fine-tuning/training modes.")
    parser.add_argument("--epsilons", nargs="+", type=int, default=EPSILONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dp_delta", type=float, default=DP_DELTA)
    parser.add_argument("--max_grad_norm", type=float, default=DP_MAX_GRAD_NORM)
    parser.add_argument("--noise_multiplier", type=float, default=None,
                        help="Optional explicit Opacus noise multiplier. If omitted, calibrate from epsilon.")
    parser.add_argument("--dp_accountant", choices=["rdp", "gdp", "prv"], default="rdp")
    parser.add_argument("--max_physical_batch_size", type=int, default=32)
    parser.add_argument("--tag", default="richard",
                        help="Result directory suffix. Use a new tag to avoid overwriting old runs.")
    parser.add_argument("--force", action="store_true",
                        help="Rerun even when best_model.pth already exists.")
    parser.add_argument("--skip_missing_sources", action="store_true",
                        help="Skip sources whose data directory does not exist.")
    parser.add_argument("--test_data_eucan", type=Path, default=None,
                        help="Prepared EUCanImage lesion test ImageFolder to evaluate in addition to CBIS-DDSM and BCDR.")
    parser.add_argument("--evaluation_only", action="store_true",
                        help="Only evaluate existing checkpoints; fail instead of training when a checkpoint is missing.")
    return parser.parse_args()


def resolve_sources(source_args, skip_missing_sources):
    keys = list(SOURCES) if "all" in source_args else source_args
    resolved = []
    for key in keys:
        if key not in SOURCES:
            print(f"ERROR: unknown source '{key}'. Valid: {', '.join(SOURCES)} or all")
            sys.exit(1)
        source = SOURCES[key]
        if not source["path"].exists():
            msg = f"Missing source directory for {key}: {source['path']}"
            if skip_missing_sources:
                print(f"  SKIP {msg}")
                continue
            print(f"ERROR: {msg}")
            sys.exit(1)
        resolved.append((key, source))
    return resolved


def evaluate_existing_checkpoint(out_dir, args):
    checkpoint = out_dir / "best_model.pth"
    if not checkpoint.exists():
        print(f"ERROR: --evaluation_only requested but checkpoint is missing: {checkpoint}")
        sys.exit(1)
    evaluate(out_dir, args.gpu, args.test_data_eucan)


def run_evaluation_only(args, sources):
    if "pretrain" in args.pipelines:
        print("  NOTE: pipeline 'pretrain' has no per-seed external-test result and is ignored in --evaluation_only mode.")

    if "real-nodp" in args.pipelines:
        for mode in args.modes:
            for seed in args.seeds:
                evaluate_existing_checkpoint(
                    experiment_dir("real-nodp", "real", mode, args.tag, seed), args
                )

    if "real-dp" in args.pipelines:
        for mode in args.modes:
            for epsilon in args.epsilons:
                for seed in args.seeds:
                    evaluate_existing_checkpoint(
                        experiment_dir("real-dp", "real", mode, args.tag, seed, epsilon), args
                    )

    for source_key, _ in sources:
        for pipeline in ("syn-only", "ft-nodp"):
            if pipeline not in args.pipelines:
                continue
            for mode in args.modes:
                for seed in args.seeds:
                    evaluate_existing_checkpoint(
                        experiment_dir(pipeline, source_key, mode, args.tag, seed), args
                    )

        if "ft-dp" in args.pipelines:
            for mode in args.modes:
                for epsilon in args.epsilons:
                    for seed in args.seeds:
                        evaluate_existing_checkpoint(
                            experiment_dir("ft-dp", source_key, mode, args.tag, seed, epsilon), args
                        )


def main():
    args = parse_args()
    sources = resolve_sources(args.sources, args.skip_missing_sources)

    print("=" * 80)
    print("RICHARD/MAMMO_DP-STYLE REPRODUCTION RUNNER")
    print(f"Sources: {', '.join(key for key, _ in sources)}")
    print(f"Pipelines: {', '.join(args.pipelines)}")
    print(f"Modes: {', '.join(args.modes)}")
    print(f"Seeds: {args.seeds}")
    print(f"Epsilons: {args.epsilons}")
    print(f"DP: delta={args.dp_delta}, max_grad_norm={args.max_grad_norm}, "
          f"noise_multiplier={args.noise_multiplier}, accountant={args.dp_accountant}, "
          f"physical_batch={args.max_physical_batch_size}")
    print(f"GPU: {args.gpu}")
    print(f"Tag: {args.tag}")
    print(f"EUCanImage test: {args.test_data_eucan or 'not requested'}")
    print(f"Evaluation only: {args.evaluation_only}")
    print("=" * 80)

    start = time.time()

    if args.evaluation_only:
        run_evaluation_only(args, sources)
        elapsed = time.time() - start
        print(f"\nAll requested evaluations completed in {elapsed / 60:.1f} minutes ({elapsed / 3600:.1f} hours).")
        return

    if "real-nodp" in args.pipelines:
        for mode in args.modes:
            for seed in args.seeds:
                out_dir = train_real_only(mode, seed, args.gpu, args.tag, args.force, args, dp=False)
                evaluate(out_dir, args.gpu, args.test_data_eucan)

    if "real-dp" in args.pipelines:
        for mode in args.modes:
            for eps in args.epsilons:
                for seed in args.seeds:
                    out_dir = train_real_only(mode, seed, args.gpu, args.tag, args.force, args, dp=True, epsilon=eps)
                    evaluate(out_dir, args.gpu, args.test_data_eucan)

    for source_key, source in sources:
        if "syn-only" in args.pipelines:
            for mode in args.modes:
                for seed in args.seeds:
                    out_dir = train_synthetic_only(source_key, source, mode, seed, args.gpu, args.tag, args.force)
                    evaluate(out_dir, args.gpu, args.test_data_eucan)

        if "pretrain" in args.pipelines or "ft-nodp" in args.pipelines or "ft-dp" in args.pipelines:
            if "pretrain" in args.pipelines:
                train_pretrain(source_key, source, args.gpu, args.tag, args.force)
            elif not (pretrain_dir(source_key, args.tag) / "best_model.pth").exists():
                train_pretrain(source_key, source, args.gpu, args.tag, args.force)

        if "ft-nodp" in args.pipelines:
            for mode in args.modes:
                for seed in args.seeds:
                    out_dir = finetune(source_key, source, mode, seed, args.gpu, args.tag, args.force, args, dp=False)
                    evaluate(out_dir, args.gpu, args.test_data_eucan)

        if "ft-dp" in args.pipelines:
            for mode in args.modes:
                for eps in args.epsilons:
                    for seed in args.seeds:
                        out_dir = finetune(source_key, source, mode, seed, args.gpu, args.tag, args.force, args, dp=True, epsilon=eps)
                        evaluate(out_dir, args.gpu, args.test_data_eucan)

    elapsed = time.time() - start
    print(f"\nAll requested runs completed in {elapsed / 60:.1f} minutes ({elapsed / 3600:.1f} hours).")


if __name__ == "__main__":
    main()
