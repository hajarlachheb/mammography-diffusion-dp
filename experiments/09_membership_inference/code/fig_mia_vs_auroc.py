"""Figure: membership risk (offline LiRA MIA AUROC) against CBIS-DDSM test AUROC over training.

Reads CKPT_STUDY_SUMMARY.csv in this folder and writes FIG_MIA_VS_AUROC.pdf/.png.
eps 0.1 is left out: every eps 0.1 point lies in the near-chance band (see paper text).
Markers are layered by size so smaller ones stay visible: circle (no DP) on top,
then diamond (eps 6) and square (eps 1) at the bottom.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
df = pd.read_csv(HERE.parent / "results" / "ckpt_study" / "CKPT_STUDY_SUMMARY.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 9,
    "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "pdf.fonttype": 42,
})

COLORS = {"Real": "#2a7de1", "Mixed": "#f07230", "Pretrain": "#12b38c"}
# eps -> (marker, size, line style, zorder): smaller markers drawn above larger ones
EPS = {
    float("inf"): ("o", 6.2, "-", 7),
    6.0: ("D", 5.4, (0, (5, 1.5, 1, 1.5)), 6),
    1.0: ("s", 6.4, (0, (4, 2)), 5),
}
EPS_LABEL = {float("inf"): r"$\varepsilon=\infty$", 6.0: r"$\varepsilon=6$",
             1.0: r"$\varepsilon=1$", 0.1: r"$\varepsilon=0.1$"}

def draw(ax, bb, xlim, ylim, labels, inset=False):
    ax.axhspan(0.45, 0.55, color="0.93", zorder=0, lw=0)
    ax.axhline(0.5, color="0.7", lw=0.6, ls=(0, (2, 2)), zorder=0.5)
    sub = df[df.backbone == bb]
    scale = 1.15 if inset else 1.0
    for eps, (marker, ms, ls, z) in EPS.items():
        for strat, col in COLORS.items():
            s = sub[(sub.epsilon == eps) & (sub.strategy == strat)].sort_values("epoch")
            if s.empty:
                continue
            thick = strat == "Real" and eps == float("inf")
            ax.plot(s.cbis_auroc_mean, s.mia_auroc_mean, color=col, ls=ls,
                    lw=2.6 if thick else 1.15, alpha=0.95 if thick else 0.85, zorder=2 + (0.5 if thick else 0))
            ax.plot(s.cbis_auroc_mean, s.mia_auroc_mean, ls="none", marker=marker, ms=ms * scale,
                    mfc=col, mec="white", mew=0.7, zorder=z)
            if thick:
                for _, r in s.iterrows():
                    e = int(r.epoch)
                    if e not in labels:
                        continue
                    dx, dy = labels[e]
                    ax.annotate(str(e), (r.cbis_auroc_mean, r.mia_auroc_mean), xytext=(dx, dy),
                                textcoords="offset points", fontsize=7.5, color="0.2", va="center",
                                ha="center", zorder=9,
                                arrowprops=dict(arrowstyle="-", color="0.45", lw=0.5, shrinkA=0, shrinkB=3.5))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(color="0.9", lw=0.6, zorder=0)
    ax.set_axisbelow(True)


# panel: backbone, title, x range, epoch labels, inset region, inset position, inset labels
PANELS = [
    ("swin", "Swin-T", (0.53, 0.805),
     {15: (14, -3), 50: (14, 2), 100: (14, 3), 200: (14, -2), 300: (14, 0)},
     ((0.700, 0.800), (0.475, 0.575)), [0.10, 0.40, 0.42, 0.54], {5: (-12, -8)}),
    ("dino", "DINOv3", (0.49, 0.845),
     {50: (-14, 2), 100: (10, 9), 200: (8, -11), 300: (-6, 11)},
     ((0.765, 0.835), (0.495, 0.562)), [0.10, 0.40, 0.44, 0.54], {5: (5, 11), 15: (7, 11)}),
]

fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.8), sharey=True)
for ax, (bb, title, xlim, labs, (ixl, iyl), ipos, ilabs) in zip(axes, PANELS):
    draw(ax, bb, xlim, (0.445, 0.83), labs)
    ax.text(xlim[0] + 0.004, 0.553, "near chance (0.45 to 0.55)", ha="left", va="bottom", color="0.45", fontsize=7.5)
    ax.set_title(title, pad=4)
    ax.set_ylabel("MIA AUROC (offline LiRA)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ins = ax.inset_axes(ipos)
    draw(ins, bb, ixl, iyl, ilabs, inset=True)
    ins.tick_params(labelsize=6.5, length=2, pad=1.5)
    ins.set_facecolor("white")
    for sp in ins.spines.values():
        sp.set_color("0.55"); sp.set_linewidth(0.7)
    ins.set_title("enlarged: grey box", fontsize=7, color="0.4", pad=2)
    ind = ax.indicate_inset_zoom(ins, edgecolor="0.45", alpha=0.9, lw=0.8)
    for c in ind.connectors:
        c.set_visible(False)
axes[-1].set_xlabel("CBIS-DDSM test AUROC")
axes[0].set_xlabel("CBIS-DDSM test AUROC")

handles = [Line2D([], [], color=c, lw=2.4, label=k) for k, c in COLORS.items()]
for eps in (float("inf"), 6.0, 1.0):
    marker, ms, ls, _ = EPS[eps]
    handles.append(Line2D([], [], color="0.3", ls=ls, lw=1.2, marker=marker, ms=ms - 0.5,
                          mfc="0.3", mec="white", label=EPS_LABEL[eps]))
fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8,
           handlelength=2.6, columnspacing=1.3, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(REPO / "figures" / f"FIG_MIA_VS_AUROC.{ext}", dpi=220)
print("saved")
