"""
Policies used in training and evaluation.

  QNetwork / DQNPolicy  - learned value-based agent (also used for the contextual bandit, gamma = 0)
  ObsNormalizer         - fixed mean/std estimated from random-policy episodes
  fixed policies, random policy, and a hidden-information oracle (reference only)
"""

import numpy as np
import torch
import torch.nn as nn

from env import N_CONTINUOUS, OBS_DIM


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ObsNormalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std, 1e-3).astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return ((obs - self.mean) / self.std).astype(np.float32)

    @classmethod
    def fit(cls, env, episodes: int = 30, seed: int = 99999):
        rng = np.random.default_rng(seed)
        data = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            data.append(obs)
            done = False
            while not done:
                a = int(rng.choice(np.flatnonzero(env.action_masks())))
                obs, _, done, _, _ = env.step(a)
                data.append(obs)
        data = np.stack(data)
        mean, std = data.mean(0), data.std(0)
        # counters, one-hot, budget and time are already in [0, 1]: keep them as they are
        mean[N_CONTINUOUS:], std[N_CONTINUOUS:] = 0.0, 1.0
        return cls(mean, std)


def masked_argmax(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return q.masked_fill(~mask, -1e9).argmax(dim=-1)


class DQNPolicy:
    """Greedy policy from a trained Q-network (loaded from a saved agent file)."""

    def __init__(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["obs_dim"] != OBS_DIM:
            raise ValueError(f"{path} was trained with {ck['obs_dim']} observation values, "
                             f"the environment now has {OBS_DIM}")
        self.q = QNetwork(ck["obs_dim"], ck["n_actions"], ck["hidden"])
        self.q.load_state_dict(ck["q_state_dict"])
        self.q.eval()
        self.norm = ObsNormalizer(ck["obs_mean"], ck["obs_std"])

    @torch.no_grad()
    def __call__(self, env, obs, rng=None) -> int:
        x = torch.as_tensor(self.norm(obs)).unsqueeze(0)
        mask = torch.as_tensor(env.action_masks()).unsqueeze(0)
        return int(masked_argmax(self.q(x), mask)[0])


def fixed(action: int):
    return lambda env, obs, rng: action


def random_policy(env, obs, rng):
    return int(rng.choice(np.flatnonzero(env.action_masks())))


def oracle_reset_on_change(env, obs, rng):
    """Uses the hidden regime (reference only, not a real method):
    Reset when the regime changes, Skip on clean data, otherwise Joint-BN
    (Audio-BN for audio-only corruption), within the budget."""
    t = env.t
    regime = env.schedule[t][0]
    if t > 0 and env.schedule[t - 1] != env.schedule[t]:
        return 4
    if regime == "clean":
        return 0
    action = 1 if regime == "audio" else 3
    return action if env.action_masks()[action] else 0
