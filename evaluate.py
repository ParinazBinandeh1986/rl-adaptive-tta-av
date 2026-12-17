"""
Final evaluation on the HELD-OUT videos (never seen by the agent).

All policies see exactly the same streams. Return is reported with the
accuracy-based reward, so learned agents trained with --reward prob are
compared on the same scale as the baselines.

Examples
    python evaluate.py                    # checkpoint 42, all agents in agents/ for that checkpoint
    python evaluate.py --ckpt-seed 123
"""

import argparse
import csv
import glob
import os
import time
from collections import defaultdict

import numpy as np

from agents import DQNPolicy, fixed, oracle_reset_on_change, random_policy
from data import load_features
from env import ACTIONS, REGIMES, AdaptiveTTAEnv, split_videos
from model import load_mafnet

p = argparse.ArgumentParser()
p.add_argument("--ckpt-seed", type=int, default=42)
p.add_argument("--episodes", type=int, default=300)
p.add_argument("--lam", type=float, default=0.01)
p.add_argument("--budget", type=int, default=12)
p.add_argument("--agents", default=None, help="glob of agent files (default: all agents of this checkpoint)")
p.add_argument("--no-baselines", action="store_true", help="evaluate only the agents")
p.add_argument("--tag", default="", help="output file results/eval_<tag>_ckpt<seed>.csv")
args = p.parse_args()

feats = load_features("data/ave_rl_features_fp16.pt")
model, _, _ = load_mafnet(f"checkpoints/mafnet_seed{args.ckpt_seed}.pth")
_, eval_idx = split_videos(feats.num_videos, 0.5, seed=0)
env_k = AdaptiveTTAEnv(feats, model, eval_idx, budget=args.budget, lam=args.lam, reward_type="accuracy")
env_free = AdaptiveTTAEnv(feats, model, eval_idx, budget=None, lam=args.lam, reward_type="accuracy")
print(f"held-out videos: {len(eval_idx)} | checkpoint {args.ckpt_seed} | T={env_k.T} | budget={args.budget}")

policies = [] if args.no_baselines else [
    ("Skip (source)", env_k, fixed(0)),
    ("Audio-BN (K)", env_k, fixed(1)),
    ("Joint-BN (K)", env_k, fixed(3)),
    ("Joint-BN (no budget)", env_free, fixed(3)),
    ("Random", env_k, random_policy),
    ("Oracle: reset on change (K)", env_k, oracle_reset_on_change),
]
for path in sorted(glob.glob(args.agents or f"agents/*_ckpt{args.ckpt_seed}_*.pt")):
    try:
        label = os.path.basename(path)[:-3].replace(f"_ckpt{args.ckpt_seed}", "")
        policies.append((label, env_k, DQNPolicy(path)))
    except ValueError as err:
        print("  skipped:", err)


def run(env, policy):
    rng = np.random.default_rng(123)
    returns, acc, acc_src, updates, ep_gain, per_episode = [], [], [], [], [], []
    gain_by_regime = defaultdict(list)
    counts = np.zeros(len(ACTIONS), int)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=50000 + ep)
        done, total = False, 0.0
        while not done:
            a = policy(env, obs, rng)
            if not env.action_masks()[a]:
                a = 0
            obs, r, done, _, info = env.step(a)
            total += r
            acc.append(info["acc"]); acc_src.append(info["acc_source"])
            gain_by_regime[info["regime"]].append(info["acc"] - info["acc_source"])
            counts[a] += 1
        returns.append(total)
        updates.append(info["updates"])
        ep_gain.append(np.mean(acc[-env.T:]) - np.mean(acc_src[-env.T:]))
        per_episode.append((ep, ep_gain[-1], total, info["updates"]))
    ci = 100 * 1.96 * np.std(ep_gain) / np.sqrt(len(ep_gain))
    return dict(ret=np.mean(returns), acc=100 * np.mean(acc), gain=100 * (np.mean(acc) - np.mean(acc_src)), ci=ci,
                upd=np.mean(updates), by_reg={k: 100 * np.mean(v) for k, v in gain_by_regime.items()},
                counts=counts, per_episode=per_episode)


t0 = time.time()
rows = []
for name, env, pol in policies:
    rows.append((name, run(env, pol)))
    print(f"  done: {name} ({time.time() - t0:.0f}s)")

print(f"\n{'policy':38s} {'acc %':>6s} {'gain':>6s} {'+-95%':>6s} {'return':>7s} {'upd/ep':>6s} | "
      + " ".join(f"{r:>7s}" for r in REGIMES) + " | action counts " + str(ACTIONS))
for name, m in rows:
    reg = " ".join(f"{m['by_reg'].get(r, float('nan')):+7.2f}" for r in REGIMES)
    print(f"{name:38s} {m['acc']:6.2f} {m['gain']:+6.2f} {m['ci']:6.2f} {m['ret']:+7.3f} {m['upd']:6.1f} | {reg} | {m['counts'].tolist()}")
os.makedirs("results", exist_ok=True)
out = f"results/eval_{args.tag + '_' if args.tag else ''}ckpt{args.ckpt_seed}.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ckpt_seed", "policy", "episode", "gain", "return", "updates"])
    for name, m in rows:
        for ep, g, r, u in m["per_episode"]:
            w.writerow([args.ckpt_seed, name, ep, g, r, u])
print(f"\nper-episode results saved to {out}")
print("gain and regime columns: accuracy gain over the source model, in points.")
print("Oracle uses the hidden regime: a reference, not a fair competitor.")
