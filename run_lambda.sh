#!/bin/sh
# Lambda sweep: how does the cost per BN update change the agent's behaviour?
# Trains DQN with lambda = 0, 0.005, 0.02, 0.05 (lambda = 0.01 already exists)
# for MAFNet checkpoints 42 and 123, evaluates them on the held-out videos,
# and draws figures/fig6_lambda_tradeoff.  About 3 hours on a MacBook.
#
# Usage (inside the activated .venv):
#     caffeinate -i sh run_lambda.sh 2>&1 | tee results/run_lambda_log.txt

set -e
mkdir -p results

for s in 42 123; do
    for lam in 0 0.005 0.02 0.05; do
        echo "================ checkpoint $s, lambda $lam ================"
        python train_dqn.py --ckpt-seed $s --lam $lam
    done
    python evaluate.py --ckpt-seed $s --no-baselines --tag lambda --agents "agents/dqn_ckpt${s}_lam*_prob_s0.pt"
done

python plot_lambda.py
