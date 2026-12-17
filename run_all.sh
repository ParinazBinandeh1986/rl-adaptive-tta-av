#!/bin/sh
# Overnight run: evaluate checkpoint 42 again (to save its per-episode CSV),
# then train DQN + bandit and evaluate for the other 4 MAFNet checkpoints,
# then combine everything.  About 3.5 hours on a MacBook.
#
# Usage (inside the activated .venv):
#     caffeinate -i sh run_all.sh 2>&1 | tee results/run_all_log.txt

set -e
mkdir -p results

python evaluate.py --ckpt-seed 42

for s in 123 2024 2025 3407; do
    echo "================ checkpoint $s ================"
    python train_dqn.py --ckpt-seed $s
    python train_dqn.py --ckpt-seed $s --gamma 0
    python evaluate.py --ckpt-seed $s
done

python summarize.py
