# Reinforcement Learning for Adaptive Test-Time Adaptation in Audio-Visual Event Recognition

Course project, *Cybernetics and Reinforcement Learning* (PDEEC, FEUP), 2026/27.
Author: Parinaz Binandeh Dehaghani. Supervisor: Prof. A. Pedro Aguiar.

A deployed audio-visual model meets corrupted inputs whose type changes over time. This project
learns, from label-free signals only, **when** to adapt, **which modality** to adapt, and **when
to reset**, under a budget of adaptation updates. The adaptation itself is gradient-free: it
updates the running statistics of the audio and visual BatchNorm layers of a frozen MAFNet
(AST audio + VideoMAE visual features) on the AVE dataset, corrupted with the AVRobustBench
corruptions.

![One held-out episode](figures/fig5_episode_timeline.png)

## Main results

Held-out videos, 5 MAFNet checkpoints, 300 episodes each, budget 12 updates per 25-step episode.
Mean ± 95% CI over checkpoints.

| Policy | Accuracy gain over source (points) | BN updates / episode |
|---|---|---|
| Random | +1.42 ± 0.46 | 11.9 |
| Joint-BN, budget | +1.58 ± 1.08 | 12.0 |
| Audio-BN, budget | +1.99 ± 0.96 | 12.0 |
| Contextual bandit | +2.06 ± 0.39 | 7.6 |
| **DQN** | **+2.18 ± 0.40** | **9.0** |
| Oracle (knows the hidden regime) | +2.49 ± 0.45 | 11.7 |
| Joint-BN, no budget (25 updates) | +3.30 ± 1.08 | 25.0 |

* DQN matches or exceeds the fixed budgeted rules with fewer updates and is much more consistent
  across checkpoints (± 0.4 versus ± 1.0).
* DQN and the contextual bandit are statistically on par: the gain comes from learning the
  decision from the observations, not from long-horizon planning.
* Raising the cost per update λ halves the number of updates (9.7 → 5.0) for about 0.2 points
  of accuracy (`figures/fig6_lambda_tradeoff`).

Full tables: `results/summary.txt`, `results/lambda_summary.txt`.

## The MDP

| | |
|---|---|
| Episode | 25 decisions; a stream of 26 batches of 4 independent AVE videos |
| Regimes | clean, audio-only, visual-only, both; 6–12 batches each, random family / severity / order |
| Controlled state | running mean and variance of the audio and visual BatchNorm layers (momentum 0.3) |
| Observation (25, label-free) | fused confidence and entropy, audio-only and visual-only confidence, BN mismatch and drift per modality, their change since the last step, two counters, previous action, remaining budget, t/T |
| Actions (5) | Skip, Audio-BN, Visual-BN, Joint-BN, Reset (budget: at most 12 BN updates, action masking) |
| Reward | accuracy on the next batch minus accuracy of the unadapted model on the same batch, minus λ per update (training uses the probability of the true class instead of accuracy) |
| Terminal state | after 25 decisions |

## Repository structure

```
model.py          MAFNet architecture, checkpoint loading, BatchNorm helpers (read, reset, update)
data.py           loads the cached features; builds clean / audio / visual / both inputs
env.py            Gymnasium environment (AdaptiveTTAEnv)
agents.py         Q-network, observation normaliser, fixed policies, oracle
train_dqn.py      Double DQN training (--gamma 0 gives the contextual bandit)
evaluate.py       evaluation on the held-out videos; saves results/eval_*.csv
summarize.py      combines checkpoints: means, confidence intervals, paired differences
make_figures.py   figures 1-5
plot_lambda.py    figure 6 (lambda sweep)
check_source.py   sanity check: reproduces the constant-stream results of the related study
test_env.py       environment sanity checks and fixed-policy baselines on the training videos
diagnose.py       constant-regime diagnostic (adaptation speed, BN momentum)
run_all.sh        trains and evaluates all 5 checkpoints (about 3.5 h on a MacBook)
run_lambda.sh     lambda sweep for 2 checkpoints (about 3 h)
agents/           trained agents (.pt)
results/          logs, per-episode evaluations, summaries
figures/          all figures (PNG and PDF)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CPU is enough; everything was run on a MacBook.

## Data and model checkpoints (not included)

They are too large for the repository and derived from third-party data. Expected files:

```
data/ave_rl_features_fp16.pt      (532 MB)
checkpoints/mafnet_seed{42,123,2024,2025,3407}.pth
```

`ave_rl_features_fp16.pt` is a dictionary with `video_ids`, `labels`, `families`, `severities`,
`clean_audio` / `clean_visual` `[N, 10, 768]` and `corr_audio` / `corr_visual`
`[15, 5, N, 10, 768]` (fp16), for the N = 228 AVE test videos with clean and corrupted features.
Audio features are from `MIT/ast-finetuned-audioset-10-10-0.4593`, visual features from
`MCG-NJU/videomae-base` (10 one-second segments per video). Each checkpoint stores
`model_state_dict`, `config` and `idx_to_cat`.

## Reproducing

```bash
python check_source.py                                   # ~5 min, sanity check
python test_env.py                                       # ~8 min, baselines on training videos
caffeinate -i sh run_all.sh 2>&1 | tee results/run_all_log.txt       # ~3.5 h
caffeinate -i sh run_lambda.sh 2>&1 | tee results/run_lambda_log.txt # ~3 h
python make_figures.py                                   # ~3 min
```

(`caffeinate -i` keeps a Mac awake; omit it on other systems.)

## Limitations

The streams are simulated from independent videos; single-modality regimes combine one corrupted
modality from a bimodal benchmark with clean features of the other; agents are trained and
evaluated on two disjoint halves of 228 videos; batches of 4 make rewards noisy.

## References

* Y. Tian et al., *Audio-Visual Event Localization in Unconstrained Videos*, ECCV 2018 (AVE).
* *AVROBUSTBENCH: Benchmarking the Robustness of Audio-Visual Recognition Models at Test-Time*, arXiv:2506.00358, 2025.
* S. Schneider et al., *Improving Robustness Against Common Corruptions by Covariate Shift Adaptation*, NeurIPS 2020.
* H. van Hasselt, A. Guez, D. Silver, *Deep Reinforcement Learning with Double Q-Learning*, AAAI 2016.
