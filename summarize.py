"""
Combine the evaluations of all MAFNet checkpoints (results/eval_ckpt*.csv).

Table 1: every policy, mean over checkpoints +- 95% confidence interval
         (t-distribution, one value per checkpoint).
Table 2: paired comparison of the DQN agent against every other policy.
         Same streams for both policies, so the per-episode difference
         removes most of the noise.

Run:  python summarize.py
Output also saved to results/summary.txt
"""

import glob
import io
import sys

import numpy as np
import pandas as pd

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

files = sorted(glob.glob("results/eval_ckpt*.csv"))
if not files:
    sys.exit("no results/eval_ckpt*.csv files found: run evaluate.py first")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["gain"] *= 100  # points
ckpts = sorted(df.ckpt_seed.unique())
n = len(ckpts)
out = io.StringIO()


def p(*a):
    print(*a); print(*a, file=out)


def ci(values):
    values = np.asarray(values, float)
    if len(values) < 2:
        return float(values.mean()), float("nan")
    return float(values.mean()), T95.get(len(values) - 1, 1.96) * float(values.std(ddof=1)) / np.sqrt(len(values))


p(f"checkpoints: {ckpts}   episodes per checkpoint and policy: {df.groupby(['ckpt_seed', 'policy']).size().min()}")
per_ckpt = df.groupby(["policy", "ckpt_seed"]).agg(gain=("gain", "mean"), ret=("return", "mean"),
                                                   upd=("updates", "mean")).reset_index()

p(f"\nTable 1. Mean over {n} checkpoints (+- 95% CI across checkpoints)")
p(f"{'policy':34s} {'acc gain (pts)':>18s} {'return':>16s} {'updates/ep':>11s}")
order = per_ckpt.groupby("policy").gain.mean().sort_values().index
for pol in order:
    s = per_ckpt[per_ckpt.policy == pol]
    g, gci = ci(s.gain); r, rci = ci(s.ret)
    p(f"{pol:34s} {g:+8.2f} +- {gci:5.2f}   {r:+7.3f} +- {rci:5.3f} {s.upd.mean():11.1f}")

dqn_names = [x for x in df.policy.unique() if x.startswith("dqn")]
for dqn in dqn_names:
    p(f"\nTable 2. Paired difference: {dqn} minus other policy")
    p(f"{'other policy':34s} {'gain diff (pts)':>18s} {'return diff':>16s} {'DQN better in':>14s}")
    a = df[df.policy == dqn].set_index(["ckpt_seed", "episode"])
    for pol in order:
        if pol == dqn:
            continue
        b = df[df.policy == pol].set_index(["ckpt_seed", "episode"])
        d = (a[["gain", "return"]] - b[["gain", "return"]]).dropna().reset_index()
        by_ckpt = d.groupby("ckpt_seed")[["gain", "return"]].mean()
        g, gci = ci(by_ckpt.gain); r, rci = ci(by_ckpt["return"])
        wins = int((by_ckpt["return"] > 0).sum())
        p(f"{pol:34s} {g:+8.2f} +- {gci:5.2f}   {r:+7.3f} +- {rci:5.3f}   {wins}/{len(by_ckpt)} ckpts")

p("\nA difference is clearly real when its interval does not include 0.")
p("Return = accuracy gain over source per step, summed over the episode, minus lambda per BN update.")
with open("results/summary.txt", "w") as f:
    f.write(out.getvalue())
print("\nsaved results/summary.txt")
