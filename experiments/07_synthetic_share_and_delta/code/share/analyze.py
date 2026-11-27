# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: f16686e70a9c808125901863324777972ae40f4e420b4842778854003ad96a90
"""Read-only source audit and paired cluster bootstrap of two completed lambda studies.

Run with $MDP_PYTHON analysis/midl_lambda_tuned_final/analyze.py
No training, model inference, image generation, or source-result mutation is performed.
"""
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from opacus.accountants import RDPAccountant

OUT = Path(__file__).resolve().parent
A = OUT.parent
TUNED = A / "tuned_lambda_domain_shift_20261115"
REF = A / "midl_lambda_0p20_extension_v1"
SEEDS = (42, 43, 44)
B = 5000
DRAW_SEEDS = {"cbis_ddsm": 20261026, "bcdr": 20261027}
DS = {"cbis_ddsm": "CBIS-DDSM", "bcdr": "BCDR"}
COUNTS = {0: 0, 20: 276, 33: 552, 50: 1104, 67: 2208, 73: 3000}
STEPS = {0: 9, 20: 11, 33: 13, 50: 18, 67: 26, 73: 33}
CTRL_BATCH = {20: 101, 33: 85, 50: 62, 67: 43, 73: 34}
source_hashes = {}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source(p):
    p = Path(p)
    assert p.is_file(), f"Missing source: {p}"
    source_hashes[str(p)] = sha(p)
    return p


def readj(p):
    return json.loads(source(p).read_text())


def readc(p):
    return pd.read_csv(source(p))


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")


def weighted_metrics(p, y, W):
    """Vectorized, tied-score-aware weighted AUROC and average precision.

    Integer image weights represent whole-group resampling. Zero-weight rows
    contribute neither positives nor negatives. Implements sklearn AP, not PR AUC.
    """
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1]
    result = []
    for begin in range(0, len(W), 256):
        w = W[begin:begin + 256, :][:, order]
        wp = np.add.reduceat(w * ys, starts, axis=1)
        wn = np.add.reduceat(w * (1 - ys), starts, axis=1)
        tp, fp = wp.cumsum(axis=1), wn.cumsum(axis=1)
        P, N = tp[:, -1], fp[:, -1]
        assert np.all(P > 0) and np.all(N > 0)
        roc = (wp * (N[:, None] - fp + .5 * wn)).sum(axis=1) / (P * N)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = (wp * precision).sum(axis=1) / P
        result.append(np.column_stack([roc, ap]))
    return np.concatenate(result)


def ref_dir(run):
    if run.startswith("CLEAN_RICHARD_S1_"):
        return Path("$MDP_LEGACY_RESULTS/CLEAN_RICHARD_STAGE1_v1") / run
    if run.startswith("CLEAN_RICHARD_M1_"):
        return Path("$MDP_LEGACY_RESULTS/CLEAN_RICHARD_M1_v1") / run
    if "lam0p2000" in run:
        return Path("$MDP_PRIVATE/MIDL_LAMBDA_0P20_v1") / run
    return Path("$MDP_PRIVATE/MIDL_LAMBDA_PROPORTION_v1") / run


def common_condition(row):
    kind = row["kind"]
    if kind == "baseline":
        return "real", 0
    n = int(row["n_syn"])
    if kind == "matched_control":
        share = min((20, 33, 50, 67, 73), key=lambda s: abs(COUNTS[s] / (1104 + COUNTS[s]) - float(row["lambda"])))
        return f"share{share}_matched_real", share
    share = next(s for s, count in COUNTS.items() if count == n)
    return f"share{share}", share


def metrics_scalar(y, p):
    return np.array([roc_auc_score(y, p), average_precision_score(y, p)])


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    freeze = readj(TUNED / "SOURCE_FREEZE.json")
    for f, expected in freeze.items():
        assert sha(source(TUNED / f)) == expected, f"Frozen source changed: {f}"
    locked = readj(TUNED / "TRAINING_LOCKED.json")
    assert locked["all_runs"] == 33 and locked["test_results_used"] is False
    lock_time = datetime.fromisoformat(locked["time"])
    accepted = readc(REF / "results/RUN_ACCEPTANCE.csv")
    assert len(accepted) == 33 and accepted.ACCEPTED.all()
    specs = []
    jobs = readj(TUNED / "JOBS.json")
    for j in jobs:
        condition = j["id"].rsplit("_seed", 1)[0]
        share = 0 if condition == "real" else int(re.search(r"share(\d+)", condition)[1])
        specs.append(dict(lr=.001, condition=condition, schedule_share=share,
                          kind="baseline" if share == 0 else "matched_control" if "matched" in condition else "synthetic",
                          seed=j["seed"], n_syn=j["n_syn"], n=j["n"], batch=j["batch"],
                          steps=j["steps_per_epoch"], path=TUNED / "runs" / j["id"], job=j))
    for _, r in accepted.iterrows():
        c, share = common_condition(r)
        specs.append(dict(lr=.00001, condition=c, schedule_share=share, kind=r["kind"], seed=int(r.seed),
                          n_syn=int(r.n_syn), n=int(r.N), batch=int(r.nominal_batch),
                          steps=int(r.steps_per_epoch), path=ref_dir(r.run), accepted=r.to_dict()))
    imagenet_path = Path("$TORCH_HOME/hub/checkpoints/swin_t-704ceda3.pth")
    imagenet = torch.load(source(imagenet_path), map_location="cpu", weights_only=False)
    if "state_dict" in imagenet:
        imagenet = imagenet["state_dict"]
    audits, seed_rows, allpred, shared = [], [], {}, {}
    privacy_cache = {}
    for num, spec in enumerate(specs, 1):
        d, lr = spec["path"], spec["lr"]
        tr = readj(d / "training_results.json")
        tm = readj(d / "test_metrics.json")
        ckpath = source(d / "best_model.pth")
        ck = torch.load(ckpath, map_location="cpu", weights_only=False)
        state = {k.replace("_module.", ""): v for k, v in ck["model_state_dict"].items()}
        backbone = {k: v for k, v in state.items() if not k.startswith("head.")}
        assert backbone and all(k in imagenet and torch.equal(v, imagenet[k]) for k, v in backbone.items())
        assert sum(v.numel() for k, v in state.items() if k.startswith("head.")) == 296066
        assert ck["class_to_idx"] == {"is_benign_false": 0, "is_benign_true": 1}
        assert ck["delta"] == 1e-4 and ck["dp_accountant"] == "rdp" and ck["max_grad_norm"] == 1
        assert ck["head_learning_rate"] == lr
        assert (ck["image_size"], ck["resize_mode"], ck["normalization"], ck["head_type"]) == (224, "squash", "0.5", "ref_mlp")
        assert ck["train_samples"] == spec["n"] and ck["validation_samples"] == 192
        assert spec["steps"] == math.ceil(spec["n"] / spec["batch"]) == STEPS[spec["schedule_share"]]
        assert len(tr["epsilon"]) == len(tr["val_auprc"]) == 300
        eligible = [i for i, e in enumerate(tr["epsilon"]) if 4.5 <= e <= 6.3]
        selected = max(eligible, key=lambda i: (tr["val_auprc"][i], -tr["val_loss"][i]))
        assert ck["epoch"] == selected == tm["epoch"]
        assert abs(ck["val_auprc"] - tr["val_auprc"][selected]) < 1e-12
        assert ck.get("validation_positive_class", "benign") == "benign"
        q, sigma = 1 / spec["steps"], ck["noise_multiplier"]
        def replay(epochs):
            key = (sigma, q, epochs)
            if key not in privacy_cache:
                accountant = RDPAccountant()
                accountant.history = [(sigma, q, epochs * spec["steps"])]
                privacy_cache[key] = accountant.get_epsilon(delta=1e-4)
            return privacy_cache[key]
        epsfull, epsselected = replay(300), replay(selected + 1)
        assert epsfull <= 6 + 1e-8 and abs(epsfull - tr["epsilon"][-1]) < 1e-6
        assert abs(epsselected - ck["epsilon"]) < 1e-6
        if lr == .001:
            cfg = readj(d / "CONFIG.json")
            verified = readj(d / "TRAIN_VERIFIED.json")
            ev = readj(d / "EVAL_COMPLETE.json")
            assert datetime.fromisoformat(ev["time"]) > lock_time
            args, dp = tr["rc_args"], tr["rc_dp_setup"]
            expected = dict(learning_rate=lr, delta=1e-4, epsilon=6., dp_accountant="rdp", epochs=300,
                            freeze_backbone=True, unfreeze_last_n=1, optimizer="adamw", weight_decay=1e-8,
                            label_smoothing=.1, simple_augmentation=True, normalize_05=True, seed=spec["seed"],
                            use_scheduler=False, validation_positive_class="benign")
            assert all(args[k] == v for k, v in expected.items())
            assert all(cfg[k] == spec["job"][k] for k in spec["job"])
            assert dp["sample_rate"] == q and dp["n_train"] == spec["n"]
            assert dp["noise_multiplier"] == sigma and verified["selected_epoch_0based"] == selected
            divisor = dp["expected_batch_size_opacus"]
        else:
            assert sha(ckpath) == spec["accepted"]["checkpoint_sha256"]
            assert sigma == spec["accepted"]["sigma"]
            divisor = spec["accepted"]["opacus_divisor_expected_batch"]
        assert list(ck["train_class_counts"]) == [525 + spec["n_syn"] // 2, 579 + spec["n_syn"] // 2]
        opt_groups = ck["optimizer_state_dict"]["param_groups"]
        assert all(g["lr"] == lr and g["weight_decay"] == 1e-8 for g in opt_groups)
        audit = dict(lr=lr, condition=spec["condition"], schedule_share=spec["schedule_share"], seed=spec["seed"],
                     run_path=str(d), checkpoint_sha256=sha(ckpath), n_real=1104, n_syn=spec["n_syn"],
                     n_train=spec["n"], nominal_batch=spec["batch"], steps_per_epoch=spec["steps"],
                     q=q, sigma=sigma, optimizer_steps=300 * spec["steps"], opacus_divisor=divisor,
                     delta=ck["delta"], accountant="rdp", epsilon_full=epsfull, epsilon_selected=epsselected,
                     selected_epoch_0based=selected, validation_positive_class="benign", backbone_bit_equal_imagenet=True,
                     head_parameters=296066, passed=True)
        for ds in DS:
            predpath = d / f"predictions_{ds}_test_metrics.csv"
            df = readc(predpath).sort_values("filename").reset_index(drop=True)
            assert df.filename.is_unique and df.path.is_unique
            y = df.malignant_label.to_numpy(int)
            p = df.malignant_probability.to_numpy(float)
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            assert set(y) == {0, 1}
            assert np.array_equal(y, (df.class_name == "is_benign_false").astype(int))
            assert np.array_equal(y, (df.class_index == 0).astype(int))
            assert all(Path(path).name == name for path, name in zip(df.path, df.filename))
            assert df.path.str.contains(f"/{'cbis-ddsm' if ds == 'cbis_ddsm' else 'bcdr'}/test/").all()
            pattern = r"(P_\d{5})" if ds == "cbis_ddsm" else r"patientbcdr__(\d+)_image"
            groups = df.filename.str.extract(pattern, expand=False)
            assert groups.notna().all(), f"Unparsed group in {d} {ds}"
            if df.patient_id.notna().any():
                assert np.array_equal(df.patient_id.astype(str), groups.astype(str))
            if ds not in shared:
                ug, inv = np.unique(groups, return_inverse=True)
                assert len(ug) == (212 if ds == "cbis_ddsm" else 394)
                assert len(df) == (402 if ds == "cbis_ddsm" else 1106)
                rng = np.random.default_rng(DRAW_SEEDS[ds])
                W, valid = [], []
                for draw in range(B):
                    w = np.bincount(rng.integers(len(ug), size=len(ug)), minlength=len(ug))[inv].astype(float)
                    ok = (w * y).sum() > 0 and (w * (1 - y)).sum() > 0
                    valid.append(bool(ok))
                    if ok:
                        W.append(w)
                shared[ds] = dict(names=df.filename.tolist(), paths=df.path.tolist(), groups=groups.tolist(), y=y,
                                  W=np.array(W), n_groups=len(ug), valid=np.array(valid))
                pd.DataFrame(dict(dataset=ds, filename=df.filename, path=df.path, malignant_label=y,
                                  group_id=groups)).to_csv(OUT / f"TEST_GROUPS_{ds}.csv", index=False)
            sh = shared[ds]
            assert df.filename.tolist() == sh["names"] and df.path.tolist() == sh["paths"]
            assert groups.tolist() == sh["groups"] and np.array_equal(y, sh["y"])
            point = metrics_scalar(y, p)
            saved = tm["datasets"][ds]["malignant"]
            assert saved["positive_class"] == "malignant" and saved["positive_class_index"] == 0
            assert np.max(np.abs(point - [saved["auc_roc"], saved["auc_prc"]])) < 1e-12
            # Independent sklearn checks with nonuniform weights, including tied/zero-weight rows.
            for w in np.vstack([np.ones(len(y)), sh["W"][:3]]):
                ours = weighted_metrics(p, y, w[None, :])[0]
                theirs = [roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w)]
                assert np.max(np.abs(ours - theirs)) < 1e-12
            key = (lr, spec["condition"], spec["seed"], ds)
            draws = weighted_metrics(p, y, sh["W"])
            allpred[key] = dict(point=point, draws=draws)
            seed_rows.append(dict(lr=lr, condition=spec["condition"], kind=spec["kind"], seed=spec["seed"],
                                  dataset=DS[ds], schedule_share=spec["schedule_share"] / 100,
                                  lambda_actual=spec["n_syn"] / spec["n"], synthetic_count=spec["n_syn"],
                                  real_count=1104, n_train=spec["n"], auroc=point[0], auprc=point[1],
                                  n_test_images=len(y), n_test_groups=sh["n_groups"], n_malignant=int(y.sum()),
                                  selected_epoch_0based=selected, epsilon_selected=epsselected,
                                  prediction_path=str(predpath), checkpoint_path=str(ckpath)))
        audits.append(audit)
        del ck, state, backbone
        print(f"Audited and bootstrapped {num}/66: LR={lr:g} {spec['condition']} seed{spec['seed']}", flush=True)
    # Synthetic and control share q/sigma/step budget but not per-step batch divisor.
    auditdf = pd.DataFrame(audits)
    for lr in (.001, .00001):
        for s in COUNTS:
            if s == 0:
                continue
            for seed in SEEDS:
                syn = auditdf[(auditdf.lr == lr) & (auditdf.condition == f"share{s}") & (auditdf.seed == seed)].iloc[0]
                ctl = auditdf[(auditdf.lr == lr) & (auditdf.condition == f"share{s}_matched_real") & (auditdf.seed == seed)].iloc[0]
                assert all(syn[k] == ctl[k] for k in ("q", "sigma", "steps_per_epoch", "optimizer_steps", "epsilon_full"))
    assert auditdf.checkpoint_sha256.is_unique
    seeddf = pd.DataFrame(seed_rows)
    seeddf.to_csv(OUT / "LAMBDA_SEED_RESULTS.csv", index=False, float_format="%.17g")
    auditdf.to_csv(OUT / "RUN_AUDIT.csv", index=False, float_format="%.17g")
    summaries, contrasts, stored = [], [], {}
    for lr in (.001, .00001):
        for condition in dict.fromkeys(s["condition"] for s in specs if s["lr"] == lr):
            for ds in DS:
                rr = [allpred[(lr, condition, seed, ds)] for seed in SEEDS]
                points = np.array([r["point"] for r in rr])
                draws = np.array([r["draws"] for r in rr]).mean(axis=0)
                stored[f"lr{lr:g}_{condition}_{ds}"] = np.array([r["draws"] for r in rr])
                meta = seeddf[(seeddf.lr == lr) & (seeddf.condition == condition) & (seeddf.dataset == DS[ds])].iloc[0]
                for i, metric in enumerate(("AUROC", "AUPRC")):
                    sd = points[:, i].std(ddof=1)
                    lo, hi = np.quantile(draws[:, i], [.025, .975])
                    t = student_t.ppf(.975, 2) * sd / np.sqrt(3)
                    summaries.append(dict(lr=lr, condition=condition, kind=meta.kind, dataset=DS[ds], metric=metric,
                                          lambda_actual=meta.lambda_actual, schedule_share=meta.schedule_share,
                                          synthetic_count=int(meta.synthetic_count), seeds=3, mean=points[:, i].mean(),
                                          seed_sd=sd, seed_t95_lower=points[:, i].mean() - t,
                                          seed_t95_upper=points[:, i].mean() + t,
                                          bootstrap_ci_lower=lo, bootstrap_ci_upper=hi, valid_bootstrap_draws=len(draws)))
        for share, count in COUNTS.items():
            if share == 0:
                continue  # Baseline self-contrast is trivial; no distinct matched control at lambda=0.
            for comparator in ("real", f"share{share}_matched_real"):
                for ds in DS:
                    a = [allpred[(lr, f"share{share}", seed, ds)] for seed in SEEDS]
                    b = [allpred[(lr, comparator, seed, ds)] for seed in SEEDS]
                    delta = np.array([x["point"] - y["point"] for x, y in zip(a, b)])
                    bootdelta = np.mean([x["draws"] - y["draws"] for x, y in zip(a, b)], axis=0)
                    for i, metric in enumerate(("AUROC", "AUPRC")):
                        mean, sd = delta[:, i].mean(), delta[:, i].std(ddof=1)
                        lo, hi = np.quantile(bootdelta[:, i], [.025, .975])
                        halfwidth = student_t.ppf(.975, 2) * sd / np.sqrt(3)
                        contrasts.append(dict(dataset=DS[ds], metric=metric, **{"lambda": count / (1104 + count)},
                                              synthetic_count=count, comparator=comparator, seeds=3, mean_delta=mean,
                                              seed_sd=sd, bootstrap_ci_lower=lo, bootstrap_ci_upper=hi,
                                              valid_bootstrap_draws=len(bootdelta), lr=lr, nominal_share=share,
                                              seed_t95_lower=mean - halfwidth, seed_t95_upper=mean + halfwidth,
                                              positive_seed_pairs=int((delta[:, i] > 0).sum()),
                                              seed42_delta=delta[0, i], seed43_delta=delta[1, i], seed44_delta=delta[2, i],
                                              bootstrap_ci_includes_zero=bool(lo <= 0 <= hi),
                                              seed_t95_includes_zero=bool(mean-halfwidth <= 0 <= mean+halfwidth),
                                              uncertainty="paired test-group bootstrap conditional on 3 trained seeds; exploratory, unadjusted"))
    summ = pd.DataFrame(summaries)
    contrasts = pd.DataFrame(contrasts)
    summ.to_csv(OUT / "LAMBDA_CONDITION_SUMMARY.csv", index=False, float_format="%.17g")
    contrasts[contrasts.lr == .001].to_csv(OUT / "LAMBDA_PAIRED_CONTRASTS.csv", index=False, float_format="%.17g")
    contrasts.to_csv(OUT / "LAMBDA_PAIRED_CONTRASTS_BOTH_LR.csv", index=False, float_format="%.17g")
    np.savez_compressed(OUT / "BOOTSTRAP_METRICS.npz", **stored)
    # Reproduce the accepted summary from predictions, independently of saved metric fields.
    existing = readc(TUNED / "SUMMARY.csv")
    for _, r in existing.iterrows():
        for ds in DS:
            for metric, old in (("AUROC", "auc_roc"), ("AUPRC", "auc_prc")):
                z = summ[(summ.lr == .001) & (summ.condition == r.condition) & (summ.dataset == DS[ds]) & (summ.metric == metric)].iloc[0]
                assert abs(z["mean"] - r[f"{ds}_{old}_mean"]) < 1e-12
                assert abs(z.seed_sd - r[f"{ds}_{old}_sample_sd"]) < 1e-12
    # Prior reference CSVs are rounded to four decimals; compare at stated precision.
    prior = readc(REF / "results/RESULTS_PER_SEED.csv")
    for _, r in prior.iterrows():
        refrow = accepted[(accepted.condition == r.condition) & (accepted.seed == r.seed)].iloc[0]
        condition, _ = common_condition(refrow)
        for ds in DS:
            for i, old in enumerate(("auroc", "auprc_malignant")):
                assert abs(allpred[(.00001, condition, int(r.seed), ds)]["point"][i] - r[f"{ds}_{old}"]) <= .00005000001
    # Verify current folder membership against the original frozen manifest, without touching image contents.
    manifest = readc(TUNED / "checks/INPUT_MANIFEST.csv")
    pool_audit = []
    for j in jobs:
        folder = j["data"]
        if folder in [r["folder"] for r in pool_audit]:
            continue
        rows = manifest[manifest.folder == folder]
        assert len(rows) == j["n"]
        current = {str(p) for p in Path(folder).glob("*/*") if p.is_file()}
        assert current == set(rows.file)
        assert all(str(Path(p).resolve()) == target for p, target in zip(rows.file, rows.target))
        pool_audit.append(dict(folder=folder, n=j["n"], n_syn=j["n_syn"],
                               class_counts=rows.file.map(lambda x: Path(x).parent.name).value_counts().to_dict(),
                               membership_matches_frozen_manifest=True))
    # Assert same real members and nested synthetic membership by resolved filenames.
    realpath = next(j["data"] for j in jobs if j["id"] == "real_seed42")
    realtargets = set(manifest[manifest.folder == realpath].target)
    previous_syn = set()
    for share, count in COUNTS.items():
        if share == 0:
            continue
        j = next(j for j in jobs if j["id"] == f"share{share}_seed42")
        targets = set(manifest[manifest.folder == j["data"]].target)
        assert realtargets <= targets and len(targets - realtargets) == count
        assert previous_syn <= targets - realtargets
        previous_syn = targets - realtargets
    dump("POOL_MEMBERSHIP_AUDIT.json", pool_audit)
    settings = dict(resamples_attempted=B, rng_seeds=DRAW_SEEDS, ci="percentile 2.5/97.5, numpy linear quantile",
                    seed_uncertainty="sample SD of 3 paired seed differences; separate Student t95, df=2",
                    inference="exploratory, unadjusted; no selected test optimum; no seed resampling",
                    datasets={ds: dict(images=len(v["y"]), groups=v["n_groups"], malignant=int(v["y"].sum()),
                                       valid_draws=int(v["valid"].sum()), single_class_draws=int((~v["valid"]).sum()),
                                       grouping="CBIS filename patient token" if ds == "cbis_ddsm" else "BCDR filename reconstructed patient/group token")
                              for ds, v in shared.items()},
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                    torch=torch.__version__, training_lock=locked)
    dump("BOOTSTRAP_SETTINGS.json", settings)
    # Detect any original source mutations during this run.
    for p, digest in source_hashes.items():
        assert sha(p) == digest, f"Source mutated during analysis: {p}"
    pd.DataFrame([dict(path=p, sha256=d, unchanged_after_analysis=True) for p, d in source_hashes.items()]).to_csv(OUT / "SOURCE_ARTIFACTS.csv", index=False)
    dump("ANALYSIS_COMPLETE.json", dict(completed=datetime.now().astimezone().isoformat(), run_audits=66,
                                      seed_dataset_rows=len(seeddf), tuned_paired_contrasts=40,
                                      bootstrap_draws=B, source_files_unchanged=len(source_hashes),
                                      statistics_complete=True, presentation_validation_pending=True))
    print("STATISTICAL ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
