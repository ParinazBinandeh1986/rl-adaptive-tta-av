"""
Lambda sweep figure and table (run after run_lambda.sh).

Reads results/eval_lambda_ckpt*.csv (DQN agents trained with different lambda)
and results/eval_ckpt*.csv (fixed baselines, same checkpoints, same streams).
Saves figures/fig6_lambda_tradeoff.(png|pdf) and results/lambda_summary.txt

Run:  python plot_lambda.py
"""

import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
BLUE, TEXT, TEXT2, GRAY = "#257de0", "#191919", "#666666", "#9a9a9a"
os.makedirs("figures", exist_ok=True)

lam_files = sorted(glob.glob("results/eval_lambda_ckpt*.csv"))
if not lam_files:
    raise SystemExit("no results/eval_lambda_ckpt*.csv: run run_lambda.sh first")
lam = pd.concat([pd.read_csv(f) for f in lam_files], ignore_index=True)
lam = lam[lam.policy.str.startswith("dqn")].copy()
lam["lam"] = lam.policy.map(lambda p: float(re.search(r"lam([0-9.]+)", p).group(1)))
lam["gain"] *= 100
ckpts = sorted(int(c) for c in lam.ckpt_seed.unique())

base = pd.concat([pd.read_csv(f"results/eval_ckpt{s}.csv") for s in ckpts], ignore_index=True)
base = base[~base.policy.str.startswith(("dqn", "bandit"))].copy()
base["gain"] *= 100

per = lam.groupby(["lam", "ckpt_seed"]).agg(gain=("gain", "mean"), upd=("updates", "mean")).reset_index()
mean = per.groupby("lam").agg(gain=("gain", "mean"), upd=("upd", "mean")).reset_index().sort_values("lam")
bper = base.groupby(["policy", "ckpt_seed"]).agg(gain=("gain", "mean"), upd=("updates", "mean")).reset_index()
bmean = bper.groupby("policy").agg(gain=("gain", "mean"), upd=("upd", "mean")).reset_index()

lines = [f"Lambda sweep, held-out videos, checkpoints {ckpts} (mean over checkpoints)",
         f"{'policy':32s} {'acc gain (pts)':>15s} {'updates/ep':>11s}"]
for _, r in mean.iterrows():
    lines.append(f"{'DQN, lambda = ' + format(r.lam, 'g'):32s} {r.gain:+15.2f} {r.upd:11.1f}")
for _, r in bmean.sort_values("gain").iterrows():
    if r.policy != "Skip (source)":
        lines.append(f"{r.policy:32s} {r.gain:+15.2f} {r.upd:11.1f}")
print("\n".join(lines))
open("results/lambda_summary.txt", "w").write("\n".join(lines) + "\n")

fig, ax = plt.subplots(figsize=(3.4, 2.4))
for s in ckpts:                                    # each checkpoint, faint
    d = per[per.ckpt_seed == s].sort_values("lam")
    ax.plot(d.upd, d.gain, "-", color=BLUE, alpha=0.25, linewidth=0.8)
ax.plot(mean.upd, mean.gain, "-o", color=BLUE, linewidth=1.8, markersize=5,
        markeredgecolor="white", markeredgewidth=1)
for i, (_, r) in enumerate(mean.iterrows()):      # short labels, alternating below / above
    dy = -10 if i % 2 == 0 else 7
    ax.annotate(f"{r.lam:g}".replace("0.", "."), (r.upd, r.gain), xytext=(0, dy),
                textcoords="offset points", ha="center", va="center", fontsize=6.5, color=BLUE)
short = {"Random": "Random", "Joint-BN (K)": "Joint-BN, budget", "Audio-BN (K)": "Audio-BN, budget",
         "Oracle: reset on change (K)": "Oracle", "Joint-BN (no budget)": "Joint-BN, no budget"}
for _, r in bmean.iterrows():
    if r.policy in short:
        ax.plot(r.upd, r.gain, "D" if r.policy.startswith(("Oracle", "Joint-BN (no")) else "o",
                color=GRAY, markersize=5, markeredgecolor="white", markeredgewidth=1)
        ax.annotate(short[r.policy], (r.upd, r.gain), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=TEXT2)
ax.set_xlabel("BN updates per episode (cost)")
ax.set_ylabel("accuracy gain over source (points)")
ax.set_xlim(0, 32)
ax.grid()
ax.set_title(f"DQN for update cost λ (blue numbers), {len(ckpts)} ckpts", loc="left")
for ext in ("png", "pdf"):
    fig.savefig(f"figures/fig6_lambda_tradeoff.{ext}", dpi=200)
print("saved figures/fig6_lambda_tradeoff")
