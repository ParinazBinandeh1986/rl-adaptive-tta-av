"""
Step 3 check: does the model load correctly on the MacBook, and do the numbers
match the related study?

For each of the 5 checkpoints it computes, on the 228 test videos:
  1) clean accuracy (no adaptation)
  2) mean accuracy over the 74 corruption conditions for:
       Source     : no adaptation
       Audio-BN   : causal update of the audio BN statistics
       Visual-BN  : causal update of the visual BN statistics
       Joint-BN   : causal update of both
     Each condition is one shuffled stream of batches of 4 videos.
     Causal = predict the batch first, then update the statistics with it.

Reference values from the related study (229 videos, 5 seeds, shuffled streams):
  Source 65.31 %, Joint-BN 74.16 %.
Small differences (well under 1 point) are expected: 228 instead of 229 videos,
a different shuffle, and float32 on CPU instead of float16 on GPU.

Run from the project folder:
    python check_source.py
"""

import time
import torch

from data import load_features
from model import load_mafnet, get_bn_state, set_bn_state, update_bn

SEEDS = [42, 123, 2024, 2025, 3407]
BATCH = 4
METHODS = {"Source": [], "Audio-BN": ["audio"], "Visual-BN": ["visual"], "Joint-BN": ["audio", "visual"]}

torch.set_num_threads(max(1, torch.get_num_threads()))
feats = load_features("data/ave_rl_features_fp16.pt")
N = feats.num_videos
conditions = feats.conditions()
print(f"videos: {N} | conditions: {len(conditions)}")


@torch.no_grad()
def stream_accuracy(model, source_state, cond, modalities, perm):
    """One shuffled stream over all videos of one condition. Returns accuracy."""
    set_bn_state(model, source_state)
    correct = 0
    for start in range(0, N, BATCH):
        idx = perm[start:start + BATCH]
        v, a, y = feats.get(idx, audio=cond, visual=cond)
        pred = model(v, a).argmax(dim=1)            # 1) predict first
        correct += (pred == y).sum().item()
        update_bn(model, v, a, modalities)          # 2) then update (no-op for Source)
    return correct / N


summary = {m: [] for m in METHODS}
clean_accs = []
t0 = time.time()
for seed in SEEDS:
    model, idx_to_cat, _ = load_mafnet(f"checkpoints/mafnet_seed{seed}.pth")
    source_state = get_bn_state(model)

    # 1) clean accuracy
    correct = 0
    with torch.no_grad():
        for start in range(0, N, BATCH):
            idx = torch.arange(start, min(start + BATCH, N))
            v, a, y = feats.get(idx)
            correct += (model(v, a).argmax(1) == y).sum().item()
    clean_accs.append(correct / N)

    # 2) corrupted conditions
    g = torch.Generator().manual_seed(seed)
    per_method = {m: [] for m in METHODS}
    for cond in conditions:
        perm = torch.randperm(N, generator=g)      # same stream for all methods
        for m, mods in METHODS.items():
            per_method[m].append(stream_accuracy(model, source_state, cond, mods, perm))
    set_bn_state(model, source_state)

    line = f"seed {seed:4d} | clean {100*clean_accs[-1]:6.2f}"
    for m in METHODS:
        acc = sum(per_method[m]) / len(per_method[m])
        summary[m].append(acc)
        line += f" | {m} {100*acc:6.2f}"
    print(line + f"   ({time.time()-t0:.0f}s)")

print("\n=========== mean over 5 seeds ===========")
print(f"Clean      {100*sum(clean_accs)/len(clean_accs):6.2f} %")
for m in METHODS:
    print(f"{m:10s} {100*sum(summary[m])/len(summary[m]):6.2f} %")
print("\nReference (related study): Source 65.31 %, Joint-BN 74.16 %")
