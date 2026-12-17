"""
Loads the cached AVE features prepared for the RL project.

File: data/ave_rl_features_fp16.pt
    video_ids    list[str], length N (228)
    labels       LongTensor [N]
    families     list[str], 15 corruption families
    severities   [1, 2, 3, 4, 5]
    clean_audio  [N, 10, 768] fp16      clean_visual  [N, 10, 768] fp16
    corr_audio   [F, S, N, 10, 768] fp16
    corr_visual  [F, S, N, 10, 768] fp16
    available    BoolTensor [F, S, N]
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

# Excluded from all results in the related study (audio part inconsistent with the severity scale).
EXCLUDED_CONDITIONS = {("compression", 1)}


@dataclass
class AVEFeatures:
    video_ids: List[str]
    labels: torch.Tensor
    families: List[str]
    severities: List[int]
    clean_audio: torch.Tensor
    clean_visual: torch.Tensor
    corr_audio: torch.Tensor
    corr_visual: torch.Tensor
    available: torch.Tensor

    @property
    def num_videos(self) -> int:
        return len(self.video_ids)

    def conditions(self, include_excluded: bool = False) -> List[Tuple[str, int]]:
        out = []
        for f in self.families:
            for s in self.severities:
                if include_excluded or (f, s) not in EXCLUDED_CONDITIONS:
                    out.append((f, s))
        return out

    def get(self, idx: torch.Tensor, audio: Optional[Tuple[str, int]] = None,
            visual: Optional[Tuple[str, int]] = None):
        """Features for videos `idx` as float32.

        audio / visual: (family, severity) to corrupt that modality, or None for clean.
        This allows audio-only, visual-only, both, or clean regimes.
        Returns (visual_seq [B,10,768], audio_seq [B,10,768], labels [B]).
        """
        if audio is None:
            a = self.clean_audio[idx]
        else:
            fi, si = self.families.index(audio[0]), self.severities.index(audio[1])
            a = self.corr_audio[fi, si, idx]
        if visual is None:
            v = self.clean_visual[idx]
        else:
            fi, si = self.families.index(visual[0]), self.severities.index(visual[1])
            v = self.corr_visual[fi, si, idx]
        return v.float(), a.float(), self.labels[idx]


def load_features(path: str = "data/ave_rl_features_fp16.pt") -> AVEFeatures:
    d = torch.load(path, map_location="cpu", weights_only=False)
    feats = AVEFeatures(
        video_ids=list(d["video_ids"]), labels=d["labels"].long(),
        families=list(d["families"]), severities=list(d["severities"]),
        clean_audio=d["clean_audio"], clean_visual=d["clean_visual"],
        corr_audio=d["corr_audio"], corr_visual=d["corr_visual"],
        available=d["available"],
    )
    assert bool(feats.available.all()), "some (condition, video) features are missing"
    return feats
