"""
Sanity checks and fixed-policy baselines for the environment (step 5 of the plan).

Checks
  A) learnable parameters never change
  B) "always Skip" gives reward exactly 0 at every step
  C) the observation has the right size and no NaN / inf
Baselines (same streams for every policy, 200 episodes on the agent-training videos)
  Skip, Audio-BN, Visual-BN, Joint-BN (budget 12), Joint-BN (no budget), Random,
  and a regime-oracle that knows the hidden regime (upper reference, no budget).
Key question: does the best action depend on the regime?
  If Audio-BN is clearly best in audio regimes and Visual-BN in visual regimes,
  there is something for the agent to learn.

Run:  python test_env.py
"""

import time
from collections import defaultdict

import numpy as np
import torch

from data import load_features
from env import ACTIONS, OBS_DIM, REGIMES, AdaptiveTTAEnv, split_videos
from model import load_mafnet

EPISODES = 200
SEED = 42

feats = load_features("data/ave_rl_features_fp16.pt")
model, _, _ = load_mafnet(f"checkpoints/mafnet_seed{SEED}.pth")
train_idx, eval_idx = split_videos(feats.num_videos, train_fraction=0.5, seed=0)
print(f"videos: train {len(train_idx)} | held-out {len(eval_idx)}")

env_k = AdaptiveTTAEnv(feats, model, train_idx, budget=12, lam=0.01)
env_free = AdaptiveTTAEnv(feats, model, train_idx, budget=None, lam=0.01)
print(f"T={env_k.T}, budget={env_k.budget}, regimes {env_k.min_len}-{env_k.max_len} batches, "
      f"BN momentum {env_k.model.audio_proj.net[2].momentum}")

params_before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])


def run(env, policy, episodes=EPISODES):
    """Returns mean episode return, mean reward per regime, action counts, mean accuracy."""
    rng = np.random.default_rng(123)
    returns, accs = [], []
    by_regime = defaultdict(list)
    counts = np.zeros(len(ACTIONS), dtype=int)
    for ep in range(episodes):
        obs, info = env.reset(seed=ep)                  # same stream for every policy
        assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all(), "bad observation"
        done, total = False, 0.0
        while not done:
            a = policy(env, obs, rng)
            if not env.action_masks()[a]:
                a = 0
            obs, r, done, _, info = env.step(a)
            assert np.isfinite(obs).all(), "bad observation"
            total += r
            by_regime[info["regime"]].append(r)
            accs.append(info["acc"])
            counts[a] += 1
        returns.append(total)
    return (float(np.mean(returns)), {k: float(np.mean(v)) for k, v in by_regime.items()},
            counts, float(np.mean(accs)))


def fixed(a):
    return lambda env, obs, rng: a


def random_policy(env, obs, rng):
    valid = np.flatnonzero(env.action_masks())
    return int(rng.choice(valid))


def regime_oracle(env, obs, rng):
    regime = env.schedule[env.t][0]          # hidden information, reference only
    # diagnose.py: Audio-BN is best for audio corruption, Joint-BN for visual and both
    return {"clean": 4, "audio": 1, "visual": 3, "both": 3}[regime]


policies = [
    ("Skip", env_k, fixed(0)),
    ("Audio-BN", env_k, fixed(1)),
    ("Visual-BN", env_k, fixed(2)),
    ("Joint-BN (K=12)", env_k, fixed(3)),
    ("Joint-BN (no budget)", env_free, fixed(3)),
    ("Random", env_k, random_policy),
    ("Regime oracle (no budget)", env_free, regime_oracle),
]

t0 = time.time()
results = {}
for name, env, pol in policies:
    results[name] = run(env, pol)
    print(f"  done: {name:28s} ({time.time() - t0:.0f}s)")

# ---- checks
params_after = torch.cat([p.detach().flatten() for p in model.parameters()])
print("\nA) parameters unchanged:", bool(torch.equal(params_before, params_after)))
skip_by_regime = results["Skip"][1]
print("B) Skip reward is 0 in every regime:", all(abs(v) < 1e-12 for v in skip_by_regime.values()))
print("C) observations finite: OK (asserted at every step)")

# ---- table
print(f"\n{'policy':28s} {'return':>8s} {'acc %':>7s} | " + " ".join(f"{r:>8s}" for r in REGIMES) + " |  action counts")
for name, (ret, by_reg, counts, acc) in results.items():
    row = " ".join(f"{by_reg.get(r, float('nan')):8.3f}" for r in REGIMES)
    print(f"{name:28s} {ret:8.3f} {100*acc:7.2f} | {row} |  {counts.tolist()}")

print("\nRegime columns: mean reward per step (accuracy gain over source, minus cost).")
a_aud, a_vis = results["Audio-BN"][1], results["Visual-BN"][1]
print(f"Key test, audio regime : Audio-BN {a_aud['audio']:.3f}  vs Visual-BN {a_vis['audio']:.3f}")
print(f"Key test, visual regime: Audio-BN {a_aud['visual']:.3f}  vs Visual-BN {a_vis['visual']:.3f}")
