"""
Diagnostic: why are the adaptation gains so small in the changing stream?

Each episode here has ONE constant regime (one corruption, 21 batches of 4 videos),
so there is no regime change. For each regime type and BN momentum we report:
  - source accuracy (no adaptation)
  - accuracy gain over source of Audio-BN / Visual-BN / Joint-BN (every step, no budget)
    in three phases of the episode: steps 1-5, 6-10, 11-20.

What we want to learn
  1) Does Audio-BN help when only the audio is corrupted (and Visual-BN for visual)?
  2) How many batches does adaptation need before it pays off (momentum 0.1, batch 4)?
  3) Does a larger momentum make adaptation fast enough for short regimes?

Run:  python diagnose.py      (about 10 minutes)
"""

import time
import numpy as np

from data import load_features
from env import AdaptiveTTAEnv, split_videos
from model import bn_layer, load_mafnet

EPISODES = 60
MOMENTA = [0.1, 0.3, 0.5]
POLICIES = {"Audio-BN": 1, "Visual-BN": 2, "Joint-BN": 3}
PHASES = {"1-5": range(1, 6), "6-10": range(6, 11), "11-20": range(11, 21)}

feats = load_features("data/ave_rl_features_fp16.pt")
model, _, _ = load_mafnet("checkpoints/mafnet_seed42.pth")
train_idx, _ = split_videos(feats.num_videos, 0.5, seed=0)


def set_momentum(m):
    for mod in ("audio", "visual"):
        bn_layer(model, mod).momentum = m


t0 = time.time()
for regime in ["audio", "visual", "both"]:
    env = AdaptiveTTAEnv(feats, model, train_idx, budget=None, lam=0.0,
                         regimes=[regime], min_regime_len=21, max_regime_len=21)
    print(f"\n=== regime: {regime} (constant for the whole episode) ===")
    for mom in MOMENTA:
        set_momentum(mom)
        src_acc, rows = [], {}
        for name, action in POLICIES.items():
            gains = {p: [] for p in PHASES}
            for ep in range(EPISODES):
                env.reset(seed=ep)
                done = False
                while not done:
                    _, r, done, _, info = env.step(action)
                    for p, rng in PHASES.items():
                        if env.t in rng:
                            gains[p].append(r)
                    if name == "Audio-BN":
                        src_acc.append(info["acc_source"])
            rows[name] = {p: 100 * np.mean(v) for p, v in gains.items()}
        print(f"  momentum {mom}: source acc {100*np.mean(src_acc):5.1f} %   "
              f"(gain over source, in points, by step)")
        for name, g in rows.items():
            print(f"      {name:10s}  " + "  ".join(f"steps {p:>5s}: {v:+6.2f}" for p, v in g.items()))
    print(f"  ({time.time() - t0:.0f}s)")

set_momentum(0.1)
