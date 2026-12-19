"""Phase 8 dose-response figure: what a planted desync costs the trained policy."""

import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM = "#2a78d6"       # slot 1: a trained policy's measured coverage
BASE = "#eb6834"      # slot 2: the clean matched baseline
SURFACE = "#faf9f5"
INK = "#1a1a19"
MUTED = "#6b6b68"
GRID = "#dedcd6"

D = json.load(open("/Users/aviad/hvdq-p8/results/phase8_analysis.json"))
arms = D["arms"]
order = ["clean_s1000", "clean_s1001", "r10_s1", "r10_s2",
         "r25_s1", "r25_s2", "r50_s1", "r50_s2"]
rate = np.array([arms[a]["requested_rate"] for a in order])
cov = np.array([arms[a]["avg_max_reward"] for a in order])
sem = np.array([arms[a]["max_reward_sem"] for a in order])

sl = D["arm_level_slope"]
b, a0 = sl["slope"], sl["intercept"]
clean_mean = cov[rate == 0].mean()
clean_spread = D["clean_vs_clean_spread"]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.33, 6.0), dpi=120,
                             gridspec_kw={"width_ratios": [1.25, 1]})
fig.patch.set_facecolor(SURFACE)

# ---- Panel A: dose-response -------------------------------------------------
ax.set_facecolor(SURFACE)
xs = np.linspace(-0.02, 0.56, 200)

# 95% confidence band for the fitted line. Pivoting a band on the slope CI alone would
# pin it to zero width at rate 0, implying the clean intercept is known exactly; it is not.
xbar = rate.mean()
sxx = ((rate - xbar) ** 2).sum()
resid = cov - (a0 + b * rate)
s2 = (resid ** 2).sum() / (len(rate) - 2)
se_fit = np.sqrt(s2 * (1.0 / len(rate) + (xs - xbar) ** 2 / sxx))
tcrit = 2.447  # t(0.975, 6)
ax.fill_between(xs, a0 + b * xs - tcrit * se_fit, a0 + b * xs + tcrit * se_fit,
                color=ARM, alpha=0.13, linewidth=0, label="fitted line, 95% CI")
ax.plot(xs, a0 + b * xs, color=ARM, linewidth=2, zorder=3,
        label=f"fitted cost: {b:+.3f} × rate")

# The clean baseline, drawn as a wide halo under a thin line so that an arm landing
# exactly on it stays visible rather than disappearing underneath.
ax.axhline(clean_mean, color=BASE, linewidth=7, alpha=0.5, zorder=2)
ax.axhline(clean_mean, color=BASE, linewidth=2, zorder=4,
           label=f"clean baseline {clean_mean:.3f}")

ax.errorbar(rate, cov, yerr=sem, fmt="none", ecolor=INK, elinewidth=1.2,
            capsize=3, alpha=0.55, zorder=5)
ax.scatter(rate, cov, s=95, color=ARM, edgecolor=SURFACE, linewidth=2, zorder=6,
           label="one trained policy (500 episodes)")

for r, c, name in zip(rate, cov, order):
    if name in ("r10_s1", "r50_s2"):
        ax.annotate(f"{c:.3f}", (r, c), textcoords="offset points",
                    xytext=(11, -3), fontsize=9, color=MUTED)
ax.annotate("two clean arms,\n0.002 apart", (0.0, clean_mean),
            textcoords="offset points", xytext=(16, -46), fontsize=9, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8,
                            shrinkA=0, shrinkB=6))

ax.set_xlabel("fraction of training episodes carrying the defect", fontsize=11, color=INK)
ax.set_ylabel("mean task coverage  (avg_max_reward)", fontsize=11, color=INK)
ax.set_title("A 0.5 s action/observation desync has a linear, measurable cost",
             fontsize=12.5, color=INK, pad=10, loc="left")
ax.set_xlim(-0.03, 0.57)
ax.set_ylim(0.52, 0.70)
ax.set_xticks([0, 0.1, 0.25, 0.5])
ax.set_xticklabels(["0\n(clean)", "0.10", "0.25", "0.50"])
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=9.5)
ax.legend(frameon=False, fontsize=9.5, loc="upper right", labelcolor=INK, ncol=1)

# ---- Panel B: matched pairs vs the noise floor ------------------------------
bx.set_facecolor(SURFACE)
pairs = D["matched_pairs"]
rates = ["0.1", "0.25", "0.5"]
xpos = np.arange(3)

bx.axhspan(-clean_spread, clean_spread, color=BASE, alpha=0.5, linewidth=0,
           label=f"training-seed noise (±{clean_spread:.3f})")
bx.axhline(0, color=BASE, linewidth=1.5, zorder=3)

for i, r in enumerate(rates):
    vals = pairs[r]
    bx.scatter([i - 0.085, i + 0.085], vals, s=85, color=ARM,
               edgecolor=SURFACE, linewidth=2, zorder=6)
    m = sum(vals) / len(vals)
    bx.plot([i - 0.23, i + 0.23], [m, m], color=ARM, linewidth=3, zorder=5)
    bx.annotate(f"mean {m:+.3f}", (i - 0.26, m), textcoords="offset points",
                xytext=(-4, -4), ha="right", fontsize=9.5, color=INK)

bx.set_xticks(xpos)
bx.set_xticklabels(["0.10", "0.25", "0.50"])
bx.set_xlabel("defect rate", fontsize=11, color=INK)
bx.set_ylabel("Δ coverage vs the clean arm\nsharing its training seed", fontsize=11, color=INK)
bx.set_title("At 10% the two replicates straddle zero", fontsize=12.5, color=INK,
             pad=10, loc="left")
bx.set_xlim(-0.95, 2.4)
bx.set_ylim(-0.1, 0.05)
bx.grid(axis="y", color=GRID, linewidth=0.8)
bx.set_axisbelow(True)
for s in ("top", "right"):
    bx.spines[s].set_visible(False)
for s in ("left", "bottom"):
    bx.spines[s].set_color(GRID)
bx.tick_params(colors=MUTED, labelsize=9.5)
bx.legend(frameon=False, fontsize=9.5, loc="lower left", labelcolor=INK)

fig.text(0.008, 0.975,
         "What a planted data defect costs a trained robot policy",
         fontsize=15.5, color=INK, va="top", fontweight="semibold")
fig.text(0.008, 0.933,
         "PushT · ACT · 8 arms × 20,000 steps × 500 evaluation episodes · "
         "defect = action track shifted 5 frames (0.5 s) against its observations",
         fontsize=10, color=MUTED, va="top")

fig.tight_layout(rect=[0, 0, 1, 0.90])
out = "/Users/aviad/Documents/hack-verifiable-dq/assets/phase8-dose-response.png"
import os
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, facecolor=SURFACE)
print("wrote", out)
