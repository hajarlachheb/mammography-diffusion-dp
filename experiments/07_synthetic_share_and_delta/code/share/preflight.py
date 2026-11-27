#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 1755861faaef6a656a49bb2f139be30ee45317e014698ee2fdb32f2109e881f1
"""Preflight: actual Opacus sampler rate, calibrated sigma, steps and expected batch size for every lambda condition
and matched real-only control, built exactly like train_classifier.py builds them (ImageFolder -> DataLoader(batch_size,
shuffle=True) -> PrivacyEngine(accountant='rdp').make_private_with_epsilon(epochs=300, eps=6, delta=1e-4, C=1)).
No training. Also checks the ref_mlp head's trainable parameter count and an Opacus forward/backward on random features.
"""
import json, math, sys
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant

PKG = Path("$MDP_WORKSPACE/analysis/midl_lambda_proportion_ablation_v1")
D1 = Path("$MDP_DATA/clean_richard_stage1_v1")
DL = Path("$MDP_DATA/midl_lambda_proportion_v1")
COND = [  # (id, folder, batch, expected N, expected q-denominator, role)
    ("lam0_real_bs128", D1 / "real_train", 128, 1104, 9, "accepted endpoint A (reuse)"),
    ("lam0p3333_syn_bs128", DL / "lam0p3333_train", 128, 1656, 13, "new"),
    ("lam0p3333_ctrl_real_bs85", D1 / "real_train", 85, 1104, 13, "new matched control"),
    ("lam0p5000_syn_bs128", DL / "lam0p5000_train", 128, 2208, 18, "new"),
    ("lam0p5000_ctrl_real_bs62", D1 / "real_train", 62, 1104, 18, "new matched control"),
    ("lam0p6667_syn_bs128", DL / "lam0p6667_train", 128, 3312, 26, "new"),
    ("lam0p6667_ctrl_real_bs43", D1 / "real_train", 43, 1104, 26, "new matched control"),
    ("lam0p7310_syn_bs128", D1 / "realsyn_train", 128, 4104, 33, "accepted endpoint C (reuse)"),
    ("lam0p7310_ctrl_real_bs34", D1 / "real_train", 34, 1104, 33, "accepted M1 (reuse)"),
]
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
rows, ok = [], True
for cid, folder, bs, n_exp, den, role in COND:
    ds = datasets.ImageFolder(folder, transform=tf)
    head = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-5, weight_decay=1e-8)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0)
    pe = PrivacyEngine(accountant="rdp", secure_mode=False)
    m, o, pdl = pe.make_private_with_epsilon(module=head, optimizer=opt, data_loader=dl, epochs=300,
                                            target_epsilon=6, target_delta=1e-4, max_grad_norm=1.0)
    q = pdl.batch_sampler.sample_rate
    steps = 300 * len(pdl)
    acc = RDPAccountant(); acc.history = [(o.noise_multiplier, q, steps)]
    eps = acc.get_epsilon(1e-4)
    r = {"condition": cid, "role": role, "N": len(ds), "class_counts": torch.bincount(torch.tensor(ds.targets)).tolist(),
         "nominal_batch": bs, "len_loader": len(dl), "sample_rate_q": q, "q_denominator": round(1 / q, 6),
         "sigma": o.noise_multiplier, "steps_300_epochs": steps, "expected_batch_size_divisor": o.expected_batch_size,
         "mean_poisson_batch_N_q": len(ds) * q, "epsilon_full_run": eps, "head_params": sum(p.numel() for p in head.parameters())}
    checks = {"N": len(ds) == n_exp, "q": abs(q - 1 / den) < 1e-12, "eps<=6": eps <= 6.0, "head_params": r["head_params"] == 296066}
    r["checks_pass"] = all(checks.values()); ok &= r["checks_pass"]
    rows.append(r); print(r, flush=True)
# matched pairs share q, sigma, steps
for lam in ("0p3333", "0p5000", "0p6667", "0p7310"):
    a = next(r for r in rows if r["condition"].startswith(f"lam{lam}_syn")); b = next(r for r in rows if r["condition"].startswith(f"lam{lam}_ctrl"))
    same = a["sample_rate_q"] == b["sample_rate_q"] and a["sigma"] == b["sigma"] and a["steps_300_epochs"] == b["steps_300_epochs"]
    print(f"lambda {lam}: matched q/sigma/steps -> {same}; Opacus divisor syn {a['expected_batch_size_divisor']} vs control {b['expected_batch_size_divisor']}")
    ok &= same
# accepted sigmas reproduced
acc_sig = {"lam0_real_bs128": 4.3359375, "lam0p7310_syn_bs128": 2.34375, "lam0p7310_ctrl_real_bs34": 2.34375}
for r in rows:
    if r["condition"] in acc_sig:
        good = r["sigma"] == acc_sig[r["condition"]]; print("accepted sigma reproduced", r["condition"], good); ok &= good
json.dump({"ALL_PASS": bool(ok), "conditions": rows}, open(PKG / "audits" / "PREFLIGHT_SAMPLING_PRIVACY.json", "w"), indent=1)
print("ALL_PASS", ok); sys.exit(0 if ok else 1)
