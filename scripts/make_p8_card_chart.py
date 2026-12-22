"""Card-sized variant of the Phase 8 dose-response figure.

make_p8_chart.py renders two panels side by side at 13.33 in. That is right for the
findings doc, where it is read at full width, but a portfolio card renders an image
into roughly 580 CSS px: each panel then gets ~280 px and the axis labels stop being
readable. This renders one panel at the card's width instead.

What the dropped panel carried -- that at a 10% defect rate the two replicates
straddle the clean baseline -- is visible in this panel already, since one rate-0.10
arm sits above the baseline and the other below it. It is annotated here rather than
given an axis of its own.

Palette is the same two categorical slots as the two-panel figure, validated against
this surface (CVD dE 24.7 protan / 32.7 tritan, normal-vision dE 33.6, contrast >= 3:1).
"""

import json
import os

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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(HERE, "results", "phase8_analysis.json")))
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

# 7.2 in at the card's ~580 px is ~80 px/in, against ~43 px/in for the two-panel
# figure: the same point sizes read about twice as large.
fig, ax = plt.subplots(figsize=(7.2, 5.1), dpi=160)
fig.patch.set_facecolor(SURFACE)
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
        label=f"fitted cost: {b:+.3f} \u00d7 rate")

# The clean baseline, drawn as a wide halo under a thin line so that an arm landing
# exactly on it stays visible rather than disappearing underneath.
ax.axhline(clean_mean, color=BASE, linewidth=7, alpha=0.5, zorder=2)
ax.axhline(clean_mean, color=BASE, linewidth=2, zorder=4,
           label=f"clean baseline {clean_mean:.3f}")

ax.errorbar(rate, cov, yerr=sem, fmt="none", ecolor=INK, elinewidth=1.2,
            capsize=3, alpha=0.55, zorder=5)
ax.scatter(rate, cov, s=110, color=ARM, edgecolor=SURFACE, linewidth=2, zorder=6,
           label="one trained policy (500 episodes)")

for r, c, name in zip(rate, cov, order):
    if name in ("r10_s1", "r10_s2"):
        ax.annotate(f"{c:.3f}", (r, c), textcoords="offset points",
                    xytext=(12, -4), fontsize=10, color=MUTED)
    elif name == "r50_s2":
        ax.annotate(f"{c:.3f}", (r, c), textcoords="offset points",
                    xytext=(13, -13), fontsize=10, color=MUTED)

ax.annotate("two clean arms,\n0.002 apart", (0.0, clean_mean),
            textcoords="offset points", xytext=(6, -104), fontsize=10, color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8,
                            shrinkA=0, shrinkB=7))

# the point the second panel of the full figure carried, kept on this one
# anchored off the x=0.10 column: on it, the bracket's stem reads as one long error
# bar joining the two arms rather than as an annotation about them
ax.annotate("at 10% the two seeds\nstraddle the baseline", (0.129, 0.6312),
            textcoords="offset points", xytext=(34, 0), fontsize=10, color=MUTED,
            va="center",
            arrowprops=dict(arrowstyle="-[, widthB=5.1, lengthB=0.5", color=MUTED,
                            linewidth=0.8, shrinkA=2, shrinkB=2))

ax.set_xlabel("fraction of training episodes carrying the defect",
              fontsize=11.5, color=INK, labelpad=8)
ax.set_ylabel("mean task coverage  (avg_max_reward)", fontsize=11.5, color=INK)
ax.set_xlim(-0.035, 0.625)
ax.set_ylim(0.52, 0.70)
ax.set_xticks([0, 0.1, 0.25, 0.5])
ax.set_xticklabels(["0\n(clean)", "0.10", "0.25", "0.50"])
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=10.5)
ax.legend(frameon=False, fontsize=10.5, loc="upper right", labelcolor=INK)

fig.text(0.012, 0.978, "What a planted data defect costs a trained robot policy",
         fontsize=15, color=INK, va="top", fontweight="semibold")
fig.text(0.012, 0.930,
         "PushT \u00b7 ACT \u00b7 8 policies \u00d7 20,000 steps \u00d7 500 evaluation episodes\n"
         "defect = the action track shifted 5 frames (0.5 s) against its observations",
         fontsize=10.5, color=MUTED, va="top", linespacing=1.45)

fig.tight_layout(rect=[0, 0, 1, 0.855])
out = os.path.join(HERE, "assets", "phase8-dose-response-card.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, facecolor=SURFACE)
print("wrote", out)
