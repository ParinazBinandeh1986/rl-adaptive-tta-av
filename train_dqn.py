"""
Train a Double DQN agent (or a contextual bandit with --gamma 0) on the
agent-training videos.

Examples
    python train_dqn.py                       # DQN, gamma 0.9, checkpoint seed 42
    python train_dqn.py --gamma 0             # contextual bandit (ignores the future)
    python train_dqn.py --ckpt-seed 123       # another MAFNet checkpoint

Output
    agents/<name>.pt         Q-network + observation normaliser + settings
    results/<name>_log.csv   one row per episode (return, accuracy, action counts)
"""

import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from agents import ObsNormalizer, QNetwork, masked_argmax
from data import load_features
from env import ACTIONS, OBS_DIM, AdaptiveTTAEnv, split_videos
from model import load_mafnet

p = argparse.ArgumentParser()
p.add_argument("--ckpt-seed", type=int, default=42)
p.add_argument("--gamma", type=float, default=0.9)
p.add_argument("--episodes", type=int, default=3000)
p.add_argument("--lam", type=float, default=0.01)
p.add_argument("--budget", type=int, default=12)
p.add_argument("--reward", choices=["accuracy", "prob"], default="prob")
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--buffer", type=int, default=50000)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--target-every", type=int, default=500)
p.add_argument("--eps-steps", type=int, default=40000)
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

name = f"{'bandit' if args.gamma == 0 else 'dqn'}_ckpt{args.ckpt_seed}_lam{args.lam}_{args.reward}_s{args.seed}"
os.makedirs("agents", exist_ok=True)
os.makedirs("results", exist_ok=True)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

feats = load_features("data/ave_rl_features_fp16.pt")
model, _, _ = load_mafnet(f"checkpoints/mafnet_seed{args.ckpt_seed}.pth")
train_idx, _ = split_videos(feats.num_videos, 0.5, seed=0)
env = AdaptiveTTAEnv(feats, model, train_idx, budget=args.budget, lam=args.lam, reward_type=args.reward)
print(f"{name}: T={env.T}, budget={env.budget}, lambda={env.lam}, reward={env.reward_type}, "
      f"gamma={args.gamma}, episodes={args.episodes}")

norm = ObsNormalizer.fit(env, episodes=30)
q = QNetwork(OBS_DIM, len(ACTIONS), args.hidden)
q_target = QNetwork(OBS_DIM, len(ACTIONS), args.hidden)
q_target.load_state_dict(q.state_dict())
opt = torch.optim.Adam(q.parameters(), lr=args.lr)

# replay buffer (numpy ring buffer)
N = args.buffer
buf_s = np.zeros((N, OBS_DIM), np.float32); buf_s2 = np.zeros((N, OBS_DIM), np.float32)
buf_a = np.zeros(N, np.int64); buf_r = np.zeros(N, np.float32); buf_d = np.zeros(N, np.float32)
buf_m2 = np.zeros((N, len(ACTIONS)), bool)
ptr, size, step = 0, 0, 0


def epsilon(step):
    return max(0.05, 1.0 - 0.95 * step / args.eps_steps)


def train_step():
    idx = rng.integers(0, size, args.batch)
    s, a, r = torch.as_tensor(buf_s[idx]), torch.as_tensor(buf_a[idx]), torch.as_tensor(buf_r[idx])
    s2, d, m2 = torch.as_tensor(buf_s2[idx]), torch.as_tensor(buf_d[idx]), torch.as_tensor(buf_m2[idx])
    with torch.no_grad():
        a2 = masked_argmax(q(s2), m2)                                   # Double DQN: online net selects
        q2 = q_target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)          # target net evaluates
        target = r + args.gamma * (1.0 - d) * q2
    q_sa = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
    loss = F.smooth_l1_loss(q_sa, target)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
    opt.step()
    return loss.item()


log_path = f"results/{name}_log.csv"
log = open(log_path, "w", newline="")
writer = csv.writer(log)
writer.writerow(["episode", "epsilon", "return", "acc", "acc_source", "loss"] + [f"n_{a}" for a in ACTIONS])
recent = deque(maxlen=100)
t0 = time.time()

for ep in range(args.episodes):
    obs, _ = env.reset(seed=ep)
    s = norm(obs)
    done, ret, accs, accs_src, losses = False, 0.0, [], [], []
    counts = np.zeros(len(ACTIONS), int)
    while not done:
        mask = env.action_masks()
        if rng.random() < epsilon(step):
            a = int(rng.choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad():
                a = int(masked_argmax(q(torch.as_tensor(s).unsqueeze(0)), torch.as_tensor(mask).unsqueeze(0))[0])
        obs2, r, done, _, info = env.step(a)
        s2 = norm(obs2)
        buf_s[ptr], buf_a[ptr], buf_r[ptr], buf_s2[ptr] = s, a, r, s2
        buf_d[ptr], buf_m2[ptr] = float(done), env.action_masks()
        ptr, size, step = (ptr + 1) % N, min(size + 1, N), step + 1
        if size >= args.warmup:
            losses.append(train_step())
        if step % args.target_every == 0:
            q_target.load_state_dict(q.state_dict())
        s, ret = s2, ret + r
        accs.append(info["acc"]); accs_src.append(info["acc_source"]); counts[a] += 1

    recent.append((ret, np.mean(accs) - np.mean(accs_src)))
    writer.writerow([ep, round(epsilon(step), 3), round(ret, 4), round(np.mean(accs), 4),
                     round(np.mean(accs_src), 4), round(np.mean(losses), 5) if losses else ""] + counts.tolist())
    if (ep + 1) % 50 == 0:
        log.flush()
        r100 = np.mean([x[0] for x in recent]); g100 = 100 * np.mean([x[1] for x in recent])
        print(f"ep {ep+1:5d} | eps {epsilon(step):.2f} | return(100) {r100:+.3f} | "
              f"acc gain over source(100) {g100:+.2f} pts | actions {counts.tolist()} | {time.time()-t0:.0f}s")

log.close()
torch.save({"q_state_dict": q.state_dict(), "obs_dim": OBS_DIM, "n_actions": len(ACTIONS),
            "hidden": args.hidden, "obs_mean": norm.mean, "obs_std": norm.std, "args": vars(args)},
           f"agents/{name}.pt")
print(f"saved agents/{name}.pt and {log_path}")
