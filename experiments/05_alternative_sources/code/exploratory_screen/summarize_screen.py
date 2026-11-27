#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: c2c4d23c3318786ca7fe720df8116fd9dc472c9061a89f0070c50070c6cc1307
"""Summarize run_richard_reproduction_experiments.py results across seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_RESULTS_DIR = Path("$MDP_LEGACY_RESULTS")
DEFAULT_SEEDS = [42, 123, 456]
DEFAULT_EPSILONS = [60, 6, 1]
DEFAULT_SOURCES = ["ccnet", "sdxl", "mcgan", "pixart", "medfusion", "smart_mcgan_ccnet"]
DEFAULT_MODES = ["head", "l2", "full"]
DEFAULT_PIPELINES = ["syn-only", "ft-nodp", "ft-dp"]

SOURCE_LABELS = {
    "ccnet": "CCNET",
    "sdxl": "SDXL",
    "mcgan": "MCGAN",
    "pixart": "PixArt",
    "medfusion": "MedFusion",
    "smart_mcgan_ccnet": "SmartMCGAN+CCNET",
    "mixed_thirds": "Mixed Thirds",
    "smart_mixed": "Smart Mixed",
}

MODE_LABELS = {
    "head": "Head",
    "l2": "L2",
    "full": "Full",
}


def result_dir(results_dir, pipeline, source, mode, tag, seed, epsilon=None):
    if pipeline == "syn-only":
        return results_dir / f"E3.1_{source}_swin_{mode}_no_dp_{tag}_seed{seed}"
    if pipeline == "ft-nodp":
        return results_dir / f"E4_{source}_pretrain_real_finetune_{mode}_{tag}_seed{seed}"
    if pipeline == "ft-dp":
        return results_dir / f"E5_{source}_ft_{mode}_dp_eps{epsilon}_{tag}_seed{seed}"
    if pipeline == "real-nodp":
        return results_dir / f"E1.1_cbis_swin_{mode}_no_dp_{tag}_seed{seed}"
    if pipeline == "real-dp":
        return results_dir / f"E2_cbis_swin_{mode}_dp_eps{epsilon}_{tag}_seed{seed}"
    raise ValueError(f"Unknown pipeline: {pipeline}")


def load_json(path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def extract_metric(metrics, dataset, metric, positive_class):
    if metrics is None:
        return None

    ds = metrics.get("datasets", {}).get(dataset)
    if ds is None:
        return None

    # New fixed evaluator with --positive_class both.
    if positive_class in ds and isinstance(ds[positive_class], dict):
        return ds[positive_class].get(metric)

    # Backward compatibility with old flat evaluator output.
    return ds.get(metric)


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "MISSING"
    return f"{np.mean(vals):.3f} +/- {np.std(vals):.3f}"


def latex_fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    return f"{np.mean(vals):.3f}\\,$\\pm$\\,{np.std(vals):.3f}"


def collect_row(results_dir, pipeline, source, mode, tag, seeds, positive_class, epsilon=None):
    cbis_auroc, cbis_auprc, bcdr_auroc, bcdr_auprc = [], [], [], []
    eucan_auroc, eucan_auprc = [], []
    found = 0

    for seed in seeds:
        metrics_path = result_dir(results_dir, pipeline, source, mode, tag, seed, epsilon) / "test_metrics.json"
        metrics = load_json(metrics_path)
        if metrics is None:
            continue
        found += 1

        cbis_auroc.append(extract_metric(metrics, "cbis_ddsm", "auc_roc", positive_class))
        cbis_auprc.append(extract_metric(metrics, "cbis_ddsm", "auc_prc", positive_class))
        bcdr_auroc.append(extract_metric(metrics, "bcdr", "auc_roc", positive_class))
        bcdr_auprc.append(extract_metric(metrics, "bcdr", "auc_prc", positive_class))
        eucan_auroc.append(extract_metric(metrics, "eucanimage", "auc_roc", positive_class))
        eucan_auprc.append(extract_metric(metrics, "eucanimage", "auc_prc", positive_class))

    return {
        "pipeline": pipeline,
        "source": source,
        "mode": mode,
        "epsilon": epsilon if epsilon is not None else "inf",
        "found": found,
        "cbis_auroc_vals": cbis_auroc,
        "cbis_auprc_vals": cbis_auprc,
        "bcdr_auroc_vals": bcdr_auroc,
        "bcdr_auprc_vals": bcdr_auprc,
        "eucan_auroc_vals": eucan_auroc,
        "eucan_auprc_vals": eucan_auprc,
    }


def build_rows(args):
    rows = []

    if "real-nodp" in args.pipelines:
        for mode in args.modes:
            rows.append(collect_row(args.results_dir, "real-nodp", "real", mode, args.tag, args.seeds, args.positive_class))

    if "real-dp" in args.pipelines:
        for mode in args.modes:
            for eps in args.epsilons:
                rows.append(collect_row(args.results_dir, "real-dp", "real", mode, args.tag, args.seeds, args.positive_class, eps))

    for source in args.sources:
        for pipeline in args.pipelines:
            if pipeline in ("real-nodp", "real-dp", "pretrain"):
                continue
            for mode in args.modes:
                if pipeline == "ft-dp":
                    for eps in args.epsilons:
                        rows.append(collect_row(args.results_dir, pipeline, source, mode, args.tag, args.seeds, args.positive_class, eps))
                else:
                    rows.append(collect_row(args.results_dir, pipeline, source, mode, args.tag, args.seeds, args.positive_class))

    return rows


def label_for(row):
    if row["source"] == "real":
        setup = "Real"
    elif row["pipeline"] == "syn-only":
        setup = f"Syn-{SOURCE_LABELS.get(row['source'], row['source'])}"
    elif row["pipeline"] == "ft-nodp":
        setup = f"{SOURCE_LABELS.get(row['source'], row['source'])}-Pre + Real-FT"
    elif row["pipeline"] == "ft-dp":
        setup = f"{SOURCE_LABELS.get(row['source'], row['source'])}-Pre + Real-FT"
    else:
        setup = row["pipeline"]
    return setup


def print_rows(rows, positive_class):
    print("=" * 164)
    print(f"Richard-style summary, positive class for AUPRC = {positive_class}")
    print("=" * 164)
    print(f"{'Training Setup':<34} {'Mode':<6} {'eps':>5} {'n':>3} {'CBIS AUROC':>17} {'CBIS AUPRC':>17} {'BCDR AUROC':>17} {'BCDR AUPRC':>17} {'EUCAN AUROC':>17} {'EUCAN AUPRC':>17}")
    print("-" * 164)
    for row in rows:
        print(
            f"{label_for(row):<34} "
            f"{MODE_LABELS.get(row['mode'], row['mode']):<6} "
            f"{str(row['epsilon']):>5} "
            f"{row['found']:>3} "
            f"{fmt(row['cbis_auroc_vals']):>17} "
            f"{fmt(row['cbis_auprc_vals']):>17} "
            f"{fmt(row['bcdr_auroc_vals']):>17} "
            f"{fmt(row['bcdr_auprc_vals']):>17} "
            f"{fmt(row['eucan_auroc_vals']):>17} "
            f"{fmt(row['eucan_auprc_vals']):>17}"
        )


def write_csv(rows, output_csv):
    if output_csv is None:
        return
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "training_setup", "mode", "epsilon", "seeds_found",
            "cbis_auroc", "cbis_auprc", "bcdr_auroc", "bcdr_auprc",
            "eucan_auroc", "eucan_auprc",
        ])
        for row in rows:
            writer.writerow([
                label_for(row),
                MODE_LABELS.get(row["mode"], row["mode"]),
                row["epsilon"],
                row["found"],
                fmt(row["cbis_auroc_vals"]),
                fmt(row["cbis_auprc_vals"]),
                fmt(row["bcdr_auroc_vals"]),
                fmt(row["bcdr_auprc_vals"]),
                fmt(row["eucan_auroc_vals"]),
                fmt(row["eucan_auprc_vals"]),
            ])
    print(f"\nCSV saved to: {output_csv}")


def print_latex(rows):
    print("\nLaTeX rows:")
    print("=" * 80)
    for row in rows:
        if row["found"] == 0:
            continue
        eps = "--" if row["epsilon"] == "inf" else row["epsilon"]
        print(
            f"{label_for(row)} & {MODE_LABELS.get(row['mode'], row['mode'])} & {eps} "
            f"& {latex_fmt(row['cbis_auroc_vals'])} & {latex_fmt(row['cbis_auprc_vals'])} "
            f"& {latex_fmt(row['bcdr_auroc_vals'])} & {latex_fmt(row['bcdr_auprc_vals'])} "
            f"& {latex_fmt(row['eucan_auroc_vals'])} & {latex_fmt(row['eucan_auprc_vals'])} \\\\"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--tag", default="richard_v2")
    parser.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    parser.add_argument("--pipelines", nargs="+", default=DEFAULT_PIPELINES,
                        choices=["syn-only", "pretrain", "ft-nodp", "ft-dp", "real-nodp", "real-dp"])
    parser.add_argument("--modes", nargs="+", default=DEFAULT_MODES, choices=["head", "l2", "full"])
    parser.add_argument("--epsilons", nargs="+", type=int, default=DEFAULT_EPSILONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--positive_class", choices=["benign", "malignant"], default="benign")
    parser.add_argument("--output_csv", type=Path, default=None)
    parser.add_argument("--latex", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = build_rows(args)
    print_rows(rows, args.positive_class)
    write_csv(rows, args.output_csv)
    if args.latex:
        print_latex(rows)


if __name__ == "__main__":
    main()
