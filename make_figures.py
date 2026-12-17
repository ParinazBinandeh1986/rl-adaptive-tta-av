"""
Figures for the final report. Saves PNG (200 dpi) and PDF to figures/.

  fig1_learning_curves   training curves of DQN and the bandit (mean over the 5 checkpoints)
  fig2_main_results      accuracy gain over source on held-out videos, +- 95% CI over checkpoints
  fig3_efficiency        accuracy gain versus BN updates per episode (accuracy-cost trade-off)
  fig4_actions_by_regime which action each agent picks in each (hidden) regime
  fig5_episode_timeline  one held-out episode: regimes, DQN actions, cumulative gain of several policies

fig1-fig3 only read results/*.csv. fig4-fig5 run the environment (about 3 minutes).

Run:  python make_figures.py
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

# validated categorical palette (fixed order) + neutrals
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT2, GRAY, LIGHT = "#191919", "#666666", "#9a9a9a", "#d9d9d9"
REGIME_COLOR = {"clean": "#e6e6e6", "audio": BLUE, "visual": ORANGE, "both": AQUA}
ACTION_COLOR = [GRAY, BLUE, ORANGE, AQUA, YELLOW]          # Skip, Audio, Visual, Joint, Reset
ACTION_NAMES = ["Skip", "Audio-BN", "Visual-BN", "Joint-BN", "Reset"]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}

NICE = {"Skip (source)": "Source (no adaptation)", "Random": "Random", "Joint-BN (K)": "Joint-BN, budget",
        "Audio-BN (K)": "Audio-BN, budget", "Oracle: reset on change (K)": "Oracle (knows regime), budget",
        "Joint-BN (no budget)": "Joint-BN, no budget"}
GROUP = {"Random": "fixed", "Joint-BN (K)": "fixed", "Audio-BN (K)": "fixed",
         "Oracle: reset on change (K)": "ref", "Joint-BN (no budget)": "ref"}


def nice(p):
    if p.startswith("dqn"):
        return "DQN (ours)"
    if p.startswith("bandit"):
        return "Contextual bandit"
    return NICE.get(p, p)


def group(p):
    return "learned" if p.startswith(("dqn", "bandit")) else GROUP.get(p, "fixed")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/{name}.{ext}", dpi=200)
    plt.close(fig)
    print("saved figures/" + name)


# ---------------------------------------------------------------- fig 1
curves = {}
for kind, color in (("dqn", BLUE), ("bandit", ORANGE)):
    runs = []
    for f in sorted(glob.glob(f"results/{kind}_ckpt*_lam0.01_prob_s0_log.csv")):
        d = pd.read_csv(f)
        runs.append(((d.acc - d.acc_source) * 100).rolling(200, min_periods=50).mean().to_numpy())
    if runs:
        n = min(len(r) for r in runs)
        curves[kind] = (np.stack([r[:n] for r in runs]), color)
if curves:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for kind, (r, color) in curves.items():
        x = np.arange(1, r.shape[1] + 1)
        ax.fill_between(x, r.min(0), r.max(0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, r.mean(0), color=color, linewidth=1.5)
        label = "DQN" if kind == "dqn" else "Contextual bandit"
        ax.annotate(label, (x[-1], r.mean(0)[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=TEXT)
    ax.set_xlabel("training episode")
    ax.set_ylabel("accuracy gain over source (points)")
    ax.grid(axis="y")
    ax.set_xlim(0, r.shape[1] * 1.18)
    ax.set_title(f"Training (200-episode mean, {r.shape[0]} checkpoints; band = min to max)", loc="left")
    save(fig, "fig1_learning_curves")

# ---------------------------------------------------------------- fig 2 and fig 3
files = sorted(glob.glob("results/eval_ckpt*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["gain"] *= 100
per = df.groupby(["policy", "ckpt_seed"]).agg(gain=("gain", "mean"), upd=("updates", "mean")).reset_index()
summ = []
for pol, s in per.groupby("policy"):
    if pol == "Skip (source)":
        continue
    k = len(s)
    ci = T95.get(k - 1, 1.96) * s.gain.std(ddof=1) / np.sqrt(k) if k > 1 else 0.0
    summ.append((pol, s.gain.mean(), ci, s.upd.mean()))
summ.sort(key=lambda r: r[1])

fig, ax = plt.subplots(figsize=(3.4, 2.4))
for i, (pol, g, ci, upd) in enumerate(summ):
    grp = group(pol)
    if grp == "ref":
        ax.barh(i, g, height=0.62, color="white", edgecolor=GRAY, hatch="////", linewidth=0.8)
    else:
        ax.barh(i, g, height=0.62, color=BLUE if grp == "learned" else LIGHT, edgecolor="white", linewidth=2)
    ax.errorbar(g, i, xerr=ci, color=TEXT, capsize=2, linewidth=0.8)
    ax.text(g + ci + 0.08, i, f"{upd:.1f} upd", va="center", fontsize=6.5, color=TEXT2)
ax.set_yticks(range(len(summ)))
ax.set_yticklabels([nice(p) for p, *_ in summ])
ax.set_xlabel(f"accuracy gain over source (points), held-out videos, {per.ckpt_seed.nunique()} checkpoints")
ax.axvline(0, color=TEXT2, linewidth=0.6)
ax.grid(axis="x")
ax.set_xlim(0, max(g + ci for _, g, ci, _ in summ) * 1.25)
ax.set_title("Mean gain ± 95% CI; text = BN updates per episode", loc="left")
save(fig, "fig2_main_results")

LABEL_POS = {"learned": (-7, 7, "right"), "Audio-BN (K)": (7, 2, "left"), "Joint-BN (K)": (7, 5, "left"),
             "Random": (7, -6, "left"), "Oracle: reset on change (K)": (7, 4, "left"),
             "Joint-BN (no budget)": (-7, 0, "right")}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for pol, g, ci, upd in summ:
    grp = group(pol)
    color = BLUE if grp == "learned" else (GRAY if grp == "fixed" else TEXT2)
    marker = "o" if grp != "ref" else "D"
    ax.errorbar(upd, g, yerr=ci, fmt=marker, color=color, markersize=6, capsize=2, linewidth=0.8,
                markeredgecolor="white", markeredgewidth=1, ecolor=color, alpha=0.9)
    dx, dy, ha = LABEL_POS.get(grp if grp == "learned" else pol, (7, -2, "left"))
    if pol.startswith("bandit"):
        dx, dy = -7, -10
    ax.annotate(nice(pol), (upd, g), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                color=TEXT, ha=ha, va="center")
ax.set_xlabel("BN updates per episode (cost)")
ax.set_ylabel("accuracy gain over source (points)")
ax.grid()
ax.set_xlim(0, 32)
ax.set_title("Accuracy versus adaptation cost (budget = 12)", loc="left")
save(fig, "fig3_efficiency")

# ---------------------------------------------------------------- fig 4 and fig 5 (run the environment)
from agents import DQNPolicy, fixed, oracle_reset_on_change   # noqa: E402
from data import load_features                                 # noqa: E402
from env import AdaptiveTTAEnv, split_videos                   # noqa: E402
from model import load_mafnet                                  # noqa: E402

CK = 42
feats = load_features("data/ave_rl_features_fp16.pt")
model, _, _ = load_mafnet(f"checkpoints/mafnet_seed{CK}.pth")
_, eval_idx = split_videos(feats.num_videos, 0.5, seed=0)
env = AdaptiveTTAEnv(feats, model, eval_idx, budget=12, lam=0.01, reward_type="accuracy")
agents = {"DQN": DQNPolicy(f"agents/dqn_ckpt{CK}_lam0.01_prob_s0.pt"),
          "Contextual bandit": DQNPolicy(f"agents/bandit_ckpt{CK}_lam0.01_prob_s0.pt")}

regimes = ["clean", "audio", "visual", "both"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), sharey=True)
for ax, (name, pol) in zip(axes, agents.items()):
    counts = {r: np.zeros(5) for r in regimes}
    for ep in range(100):
        obs, _ = env.reset(seed=50000 + ep)
        done = False
        while not done:
            regime = env.schedule[env.t][0]          # regime of the batch the decision is based on
            a = pol(env, obs)
            if not env.action_masks()[a]:
                a = 0
            counts[regime][a] += 1
            obs, _, done, _, _ = env.step(a)
    left = np.zeros(len(regimes))
    for a in range(5):
        share = np.array([100 * counts[r][a] / counts[r].sum() for r in regimes])
        ax.barh(regimes, share, left=left, color=ACTION_COLOR[a], edgecolor="white", linewidth=2,
                label=ACTION_NAMES[a])
        for i, v in enumerate(share):
            if v >= 12:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=6.5, color=TEXT)
        left += share
    ax.set_title(name, loc="left")
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of decisions (%)")
axes[0].set_ylabel("hidden regime")
axes[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(-0.05, -0.32), frameon=False)
save(fig, "fig4_actions_by_regime")

# pick a held-out episode with all four regimes and a long 'both' segment
env = AdaptiveTTAEnv(feats, model, eval_idx, budget=12, lam=0.0, reward_type="prob")
for seed in range(50000, 50300):
    env.reset(seed=seed)
    regs = [r for r, _ in env.schedule]
    if len(set(regs)) == 4 and regs.count("both") >= 7 and regs.count("audio") >= 6:
        break
# line styles, not hues: the hues are already used for regimes and actions in the panels above
policies = {"DQN": (agents["DQN"], (TEXT, "-", 2.2)),
            "Contextual bandit": (agents["Contextual bandit"], (TEXT2, "-.", 1.3)),
            "Audio-BN, budget": (fixed(1), (GRAY, ":", 1.6)),
            "Oracle (knows regime)": (oracle_reset_on_change, (TEXT2, "--", 1.3))}
traces = {}
for name, (pol, color) in policies.items():
    obs, _ = env.reset(seed=seed)
    done, cum, gains, actions = False, 0.0, [0.0], []
    while not done:
        a = pol(env, obs, None)
        if not env.action_masks()[a]:
            a = 0
        actions.append(a)
        obs, r, done, _, info = env.step(a)
        cum += 100 * r                # gain in probability of the true class (lambda = 0)
        gains.append(cum)
    traces[name] = (gains, actions, color)
schedule = [r for r, _ in env.schedule]
T = len(schedule) - 1

fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(6.8, 3.6), sharex=True,
                                    gridspec_kw={"height_ratios": [0.5, 1.0, 2.2], "hspace": 0.15})
for k, r in enumerate(schedule):
    ax0.axvspan(k - 0.5, k + 0.5, color=REGIME_COLOR[r], linewidth=0)
start = 0
for k in range(1, len(schedule) + 1):
    if k == len(schedule) or schedule[k] != schedule[start]:
        ax0.text((start + k - 1) / 2, 0.5, schedule[start], ha="center", va="center", fontsize=7, color=TEXT)
        start = k
ax0.set_yticks([]); ax0.set_ylabel("regime", rotation=0, ha="right", va="center")
for s in ax0.spines.values():
    s.set_visible(False)

dqn_actions = traces["DQN"][1]
for t, a in enumerate(dqn_actions):
    ax1.plot(t, a, "o", color=ACTION_COLOR[a], markersize=6, markeredgecolor="white", markeredgewidth=1)
ax1.set_yticks(range(5)); ax1.set_yticklabels(ACTION_NAMES)
ax1.set_ylim(-0.6, 4.6); ax1.grid(axis="y")
ax1.set_ylabel("DQN action")

ends = sorted(((g[-1], name) for name, (g, _, _) in traces.items()))
span = max(max(g) for g, _, _ in traces.values()) - min(min(g) for g, _, _ in traces.values())
label_y, last = {}, -np.inf
for y, name in ends:                      # keep end labels at least 7% of the range apart
    y = max(y, last + 0.07 * span)
    label_y[name], last = y, y
for name, (gains, _, color) in traces.items():
    c, ls, lw = color
    ax2.plot(range(len(gains)), gains, color=c, linestyle=ls, linewidth=lw)
    ax2.annotate(name, (len(gains) - 1, gains[-1]), xytext=(len(gains) + 0.3, label_y[name]),
                 textcoords="data", va="center", fontsize=7, color=TEXT)
ax2.axhline(0, color=TEXT2, linewidth=0.6)
ax2.set_ylabel("cumulative gain over source\n(prob. of true class, points)")
ax2.set_xlabel("batch (4 videos each)")
ax2.grid(axis="y")
ax2.set_xlim(-0.5, T + 6)
fig.suptitle(f"One held-out episode (checkpoint {CK}, stream seed {seed})", x=0.01, ha="left", fontsize=9)
save(fig, "fig5_episode_timeline")
