#!/usr/bin/env python3
"""Reviewer-3 item 11: pipeline schematic updated to the final protocol (LR 1e-3 shared, both backbones, three routes,
matched-schedule control, seed counts). Layout/style derived from reviewer2_20261126/figures/scripts/item20_pipeline_figure.py."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
OUT = Path(__file__).resolve().parents[1] / "figures"
INK, INK2, BLUE, ORANGE, GREEN, GREY, DP = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#00a383", "#f3f2ee", "#1f7a4d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.0, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
def box(x, y, w, h, title, body, edge, fill="white", tsize=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=tsize, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 4.3, body, ha="center", va="top", fontsize=5.6, color=INK2, linespacing=1.35)
def arrow(x0, y0, x1, y1, c=INK2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=c, lw=1.0, ls=ls))
# sources (outside the DP box)
box(0.5, 29, 18, 11.5, "CBIS-DDSM train", "1,104 real patches\n578 patients\nprivate records", BLUE)
box(0.5, 15, 18, 11, "CC-NET", "latent diffusion, no DP\n3,000 synthetic patches\n→ Real+CC-NET arm", ORANGE)
box(0.5, 1.0, 18, 11, "Pretraining (no DP)", "CC-NET images only\ninitialises the head\n(pretrain route)", GREEN, tsize=6.2)
arrow(9.5, 14.7, 9.5, 12.4, c=GREEN)
# DP box
ax.add_patch(FancyBboxPatch((22.5, 0.5), 39.5, 41.0, boxstyle="round,pad=0.2,rounding_size=1.5", fc="none", ec=DP, lw=1.2, ls=(0, (4, 2.5))))
ax.text(23.6, 41.0, "(ε, δ)-DP guarantee covers this box only", fontsize=6.0, color=DP, weight="bold", va="top")
box(24.5, 16.0, 35.5, 22.3, "DP-SGD (Opacus, RDP)",
    "Poisson sampling, C = 1, δ = 10⁻⁴, 300 epochs\nσ calibrated per arm to ε ∈ {0.1, 1, 6, 60}\n"
    "Real only:  N = 1,104,  bs 128,  q = 1/9\nReal + CC-NET:  N = 4,104,  bs 128,  q = 1/33\n"
    "CC-NET pretrain → real:  N = 1,104,  q = 1/9\nMatched schedule:  N = 1,104,  bs 34,  q = 1/33\n(control; ε = 0.1, 1, 6)", DP)
box(24.5, 2.0, 35.5, 11.6, "Frozen backbone + trainable head",
    "Swin-T (ImageNet): 768 → 384 → 2\nDINOv3 ViT-S/16: 384 → 192 → 2\nH/V flips, AdamW, LR 1e-3 (shared by all arms)", INK2, tsize=6.6)
arrow(19.0, 34.5, 24.1, 32.5)
arrow(19.0, 20.5, 24.1, 25.5, c=ORANGE, ls="--")
arrow(19.0, 6.5, 24.1, 7.5, c=GREEN, ls="--")
arrow(42.25, 15.7, 42.25, 14.0)
# selection / evaluation
box(65, 13.0, 16, 25.3, "Selection", "official val\n192 img, 102 pat.\npatient-disjoint\nmax val AUPRC\nin ε-gate\n[0.75, 1.05]·ε\nnot covered by DP", INK2, GREY)
box(84, 13.0, 15.5, 25.3, "Evaluation", "CBIS-DDSM test\n402 img, 212 pat.\nBCDR test\n1,106 img, 394 pat.\n(external)", INK2, GREY)
ax.text(91.75, 10.8, "AUROC, AUPRC\npatient-bootstrap CIs\n10 seeds (ε = 0.1, 1)\n3 seeds (ε = 6, 60)", ha="center", va="top", fontsize=5.6, color=INK2)
arrow(60.4, 27, 64.6, 27); arrow(81.4, 27, 83.6, 27)
fig.savefig(OUT / "FIG_PIPELINE_v2.pdf", bbox_inches="tight"); fig.savefig(OUT / "FIG_PIPELINE_v2.png", dpi=300, bbox_inches="tight")
