"""
Gymnasium environment: adaptive test-time adaptation of MAFNet in a changing
corruption stream.

Episode
    T = 25 decisions. The stream has T + 1 batches of 4 videos (104 videos,
    drawn without replacement from the given video split).
    Corruption regimes (clean / audio / visual / both) last 6-12 batches
    and then change. Family, severity, order and duration are random.
    BN momentum is 0.3 (diagnose.py: 0.1 is too slow for regimes of this length).

Step t (causal: predict first, then adapt)
    1) Batch t has already been predicted with the current BN statistics.
    2) The agent sees a label-free observation of batch t and chooses an action:
         0 Skip       - keep the statistics
         1 Audio-BN   - update the audio BN statistics with batch t
         2 Visual-BN  - update the visual BN statistics with batch t
         3 Joint-BN   - update both
         4 Reset      - restore the source statistics
    3) Batch t+1 is predicted with the new statistics.
       reward = Acc(batch t+1, adapted) - Acc(batch t+1, source) - lambda * cost(action)
       With reward_type="prob", Acc is replaced by the mean softmax probability of the
       true class: same meaning, much less noisy for batches of 4 videos.
       info["acc"] and info["acc_source"] always report plain accuracy.
       cost = 1 for a BN update, `reset_cost` for Reset, 0 for Skip.
    Labels are used only to compute the reward, never in the observation.

Budget
    At most K BN updates per episode. After that only Skip and Reset are allowed
    (see action_masks()). An invalid action is executed as Skip.

Observation (25 values, all label-free)
     0 fused confidence          (mean max-softmax over the batch)
     1 fused entropy             (normalised by log(num_classes))
     2 audio-only confidence     (visual input set to zero)
     3 visual-only confidence    (audio input set to zero)
     4 audio  mismatch           (batch statistics vs current running statistics)
     5 visual mismatch
     6 audio  drift              (current running statistics vs source statistics)
     7 visual drift
     8-15 change of features 0-7 since the previous step (helps detect regime changes)
    16 steps since the last adaptation action (BN update or Reset) / T
    17 BN updates since the last Reset / T
    18-22 previous action (one-hot)
    23 remaining budget / K
    24 t / T
"""

from typing import List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from data import AVEFeatures, EXCLUDED_CONDITIONS
from model import bn_inputs, bn_layer, get_bn_state, set_bn_state, update_bn

ACTIONS = ["Skip", "Audio-BN", "Visual-BN", "Joint-BN", "Reset"]
ACTION_MODALITIES = {0: [], 1: ["audio"], 2: ["visual"], 3: ["audio", "visual"], 4: []}
REGIMES = ["clean", "audio", "visual", "both"]
OBS_DIM = 25
N_CONTINUOUS = 18   # features 0-17 are normalised by the agent; the rest are already in [0, 1]


def split_videos(num_videos: int, train_fraction: float = 0.5, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Split video indices into an agent-training part and a held-out evaluation part."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_videos)
    k = int(round(num_videos * train_fraction))
    return np.sort(perm[:k]), np.sort(perm[k:])


def _stats_distance(mean_a, var_a, mean_b, var_b, eps: float = 1e-5) -> float:
    """Distance between two sets of BN statistics (per-channel Gaussians), averaged over channels."""
    d_mean = ((mean_a - mean_b) ** 2 / (var_b + eps)).mean()
    d_var = torch.log((var_a + eps) / (var_b + eps)).abs().mean()
    return float(torch.log1p(0.5 * d_mean + 0.5 * d_var))


class AdaptiveTTAEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        feats: AVEFeatures,
        model: torch.nn.Module,
        video_idx: Sequence[int],
        T: int = 25,
        batch_size: int = 4,
        budget: Optional[int] = 12,
        lam: float = 0.01,
        reset_cost: float = 0.0,
        families: Optional[List[str]] = None,
        min_regime_len: int = 6,
        max_regime_len: int = 12,
        regimes: Optional[List[str]] = None,
        bn_momentum: Optional[float] = 0.3,
        reward_type: str = "accuracy",
    ):
        super().__init__()
        self.feats, self.model = feats, model
        self.video_idx = np.asarray(video_idx)
        self.T, self.B = T, batch_size
        self.budget, self.lam, self.reset_cost = budget, lam, reset_cost
        self.min_len, self.max_len = min_regime_len, max_regime_len
        if reward_type not in ("accuracy", "prob"):
            raise ValueError("reward_type must be 'accuracy' or 'prob'")
        self.reward_type = reward_type
        self.regimes = list(regimes) if regimes is not None else list(REGIMES)
        self.replace = len(self.video_idx) < (T + 1) * batch_size
        if bn_momentum is not None:
            for m in ("audio", "visual"):
                bn_layer(model, m).momentum = bn_momentum

        fams = families if families is not None else feats.families
        self.conditions = [(f, s) for f in fams for s in feats.severities if (f, s) not in EXCLUDED_CONDITIONS]
        self.source_state = get_bn_state(model)
        self.num_classes = model.classifier[-1].out_features
        self.log_c = float(np.log(self.num_classes))

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

    # ------------------------------------------------------------------ helpers
    def _sample_schedule(self) -> List[Tuple[str, Optional[Tuple[str, int]]]]:
        """One (regime, condition) per batch, for T + 1 batches."""
        schedule, prev = [], None
        while len(schedule) < self.T + 1:
            candidates = [r for r in self.regimes if r != prev] or self.regimes
            regime = str(self.np_random.choice(candidates))
            cond = None
            if regime != "clean":
                f, s = self.conditions[int(self.np_random.integers(len(self.conditions)))]
                cond = (f, int(s))
            length = int(self.np_random.integers(self.min_len, self.max_len + 1))
            schedule += [(regime, cond)] * length
            prev = regime
        return schedule[: self.T + 1]

    def _batch(self, k: int):
        idx = torch.as_tensor(self.order[k * self.B:(k + 1) * self.B], dtype=torch.long)
        regime, cond = self.schedule[k]
        a_cond = cond if regime in ("audio", "both") else None
        v_cond = cond if regime in ("visual", "both") else None
        return self.feats.get(idx, audio=a_cond, visual=v_cond)

    @torch.no_grad()
    def _observe(self, v, a, logits) -> np.ndarray:
        p = F.softmax(logits, dim=1)
        conf = p.max(dim=1).values.mean()
        ent = (-(p * torch.log(p.clamp_min(1e-12))).sum(dim=1)).mean() / self.log_c
        conf_a = F.softmax(self.model(torch.zeros_like(v), a), dim=1).max(dim=1).values.mean()
        conf_v = F.softmax(self.model(v, torch.zeros_like(a)), dim=1).max(dim=1).values.mean()

        x = bn_inputs(self.model, v, a)
        mismatch, drift = [], []
        for m in ("audio", "visual"):
            bn = bn_layer(self.model, m)
            mismatch.append(_stats_distance(x[m].mean(0), x[m].var(0), bn.running_mean, bn.running_var))
            drift.append(_stats_distance(bn.running_mean, bn.running_var,
                                         self.source_state[f"{m}_mean"], self.source_state[f"{m}_var"]))

        prev = np.zeros(len(ACTIONS), dtype=np.float32)
        prev[self.prev_action] = 1.0
        budget_left = 1.0 if self.budget is None else (self.budget - self.updates) / self.budget
        core = np.array([conf, ent, conf_a, conf_v, *mismatch, *drift], dtype=np.float32)
        delta = core - (self.prev_core if self.prev_core is not None else core)
        self.prev_core = core
        counters = [self.since_adapt / self.T, self.updates_since_reset / self.T]
        return np.concatenate([core, delta, counters, prev, [budget_left, self.t / self.T]]).astype(np.float32)

    @torch.no_grad()
    def _accuracy(self, v, a, y, logits=None) -> float:
        if logits is None:
            logits = self.model(v, a)
        return float((logits.argmax(dim=1) == y).float().mean())

    def action_masks(self) -> np.ndarray:
        can_update = self.budget is None or self.updates < self.budget
        return np.array([True, can_update, can_update, can_update, True])

    # ------------------------------------------------------------------ API
    @torch.no_grad()
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        set_bn_state(self.model, self.source_state)
        self.order = self.np_random.choice(self.video_idx, size=(self.T + 1) * self.B,
                                            replace=self.replace)
        self.schedule = self._sample_schedule()
        self.t, self.updates, self.prev_action = 0, 0, 0
        self.prev_core, self.since_adapt, self.updates_since_reset = None, 0, 0

        v, a, y = self._batch(0)
        logits = self.model(v, a)
        self._current = (v, a)
        info = {"regime": self.schedule[0][0], "condition": self.schedule[0][1],
                "acc": self._accuracy(v, a, y, logits)}
        return self._observe(v, a, logits), info

    @torch.no_grad()
    def step(self, action: int):
        action = int(action)
        invalid = not self.action_masks()[action]
        if invalid:
            action = 0

        v, a = self._current
        cost = 0.0
        if action in (1, 2, 3):                      # BN update with batch t
            update_bn(self.model, v, a, ACTION_MODALITIES[action])
            self.updates += 1
            self.updates_since_reset += 1
            self.since_adapt = 0
            cost = 1.0
        elif action == 4:                            # Reset to source statistics
            set_bn_state(self.model, self.source_state)
            self.updates_since_reset = 0
            self.since_adapt = 0
            cost = self.reset_cost
        else:
            self.since_adapt += 1

        # predict batch t+1 with the adapted model and with the source model
        self.t += 1
        v2, a2, y2 = self._batch(self.t)
        logits = self.model(v2, a2)
        acc = self._accuracy(v2, a2, y2, logits)
        adapted_state = get_bn_state(self.model)
        set_bn_state(self.model, self.source_state)
        logits_src = self.model(v2, a2)
        acc_source = self._accuracy(v2, a2, y2, logits_src)
        set_bn_state(self.model, adapted_state)

        if self.reward_type == "prob":
            rows = torch.arange(len(y2))
            gain = float(F.softmax(logits, 1)[rows, y2].mean() - F.softmax(logits_src, 1)[rows, y2].mean())
        else:
            gain = acc - acc_source
        reward = gain - self.lam * cost
        self.prev_action = action
        self._current = (v2, a2)
        terminated = self.t >= self.T

        info = {"regime": self.schedule[self.t][0], "condition": self.schedule[self.t][1],
                "acc": acc, "acc_source": acc_source, "action": action,
                "invalid_action": invalid, "updates": self.updates}
        return self._observe(v2, a2, logits), float(reward), terminated, False, info
