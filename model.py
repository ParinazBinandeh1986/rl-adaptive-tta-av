"""
MAFNet (VideoMAE + AST, hybrid cross-attention) for the RL project.

Only the parts needed at test time are kept from the original training script:
the model architecture, checkpoint loading, and helpers for the two
BatchNorm layers that the RL agent controls.

The model works on cached features:
    visual_seq: [B, 10, 768]  (VideoMAE)
    audio_seq:  [B, 10, 768]  (AST)
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Configuration (only the fields the architecture uses)
# ============================================================
@dataclass
class ModelConfig:
    num_segments: int = 10
    visual_embed_dim: int = 768
    audio_embed_dim: int = 768
    hidden_dim: int = 512
    classifier_dropout: float = 0.5
    film_dropout: float = 0.1
    fusion_num_heads: int = 8
    fusion_num_layers: int = 1
    fusion_ffn_dim: int = 1024
    fusion_dropout: float = 0.2
    use_film_before_transformer: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


# ============================================================
# Architecture (copied from the original training script)
# ============================================================
class DenseProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        y = self.net(x.reshape(b * t, d))
        return y.reshape(b, t, -1)


class FiLM1dVisualToAudio(nn.Module):
    """Vector FiLM: visual segment embedding modulates audio segment embedding."""
    def __init__(self, visual_dim: int, audio_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gamma = nn.Linear(visual_dim, audio_dim)
        self.beta = nn.Linear(visual_dim, audio_dim)
        self.norm = nn.LayerNorm(audio_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, visual_seq: torch.Tensor, audio_seq: torch.Tensor) -> torch.Tensor:
        gamma = torch.tanh(self.gamma(visual_seq))
        beta = self.beta(visual_seq)
        modulated = (1.0 + gamma) * audio_seq + beta
        return self.norm(audio_seq + self.dropout(modulated))


class ModalityTemporalAttention(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, visual_seq: torch.Tensor, audio_seq: torch.Tensor):
        z_v = self.score(visual_seq).squeeze(-1)
        z_a = self.score(audio_seq).squeeze(-1)
        z = torch.stack([z_v, z_a], dim=1)
        lambdas = F.softmax(z.flatten(1), dim=1).view_as(z)
        visual_sum = torch.sum(lambdas[:, 0].unsqueeze(-1) * visual_seq, dim=1)
        audio_sum = torch.sum(lambdas[:, 1].unsqueeze(-1) * audio_seq, dim=1)
        fused = torch.cat([visual_sum, audio_sum], dim=1)
        return fused, lambdas


class StableCrossAttentionRefinement(nn.Module):
    def __init__(self, num_segments: int, dim: int = 512, num_heads: int = 8,
                 num_layers: int = 1, ffn_dim: int = 1024, dropout: float = 0.2):
        super().__init__()
        self.num_segments = num_segments
        self.dim = dim
        self.temporal_pos = nn.Parameter(torch.zeros(1, num_segments, dim))
        self.visual_mod = nn.Parameter(torch.zeros(1, 1, dim))
        self.audio_mod = nn.Parameter(torch.zeros(1, 1, dim))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "a2v": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                "v2a": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                "norm_v1": nn.LayerNorm(dim),
                "norm_a1": nn.LayerNorm(dim),
                "norm_v2": nn.LayerNorm(dim),
                "norm_a2": nn.LayerNorm(dim),
                "ffn_v": nn.Sequential(
                    nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(ffn_dim, dim), nn.Dropout(dropout),
                ),
                "ffn_a": nn.Sequential(
                    nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(ffn_dim, dim), nn.Dropout(dropout),
                ),
            })
            for _ in range(num_layers)
        ])
        self.cross_scale = nn.Parameter(torch.zeros(num_layers))
        self.ffn_scale = nn.Parameter(torch.zeros(num_layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, visual_seq: torch.Tensor, audio_seq: torch.Tensor):
        b, t, h = visual_seq.shape
        v = visual_seq + self.temporal_pos[:, :t, :] + self.visual_mod
        a = audio_seq + self.temporal_pos[:, :t, :] + self.audio_mod
        for i, layer in enumerate(self.layers):
            a_ctx, _ = layer["a2v"](query=a, key=v, value=v, need_weights=False)
            v_ctx, _ = layer["v2a"](query=v, key=a, value=a, need_weights=False)
            cs = torch.tanh(self.cross_scale[i])
            fs = torch.tanh(self.ffn_scale[i])
            a = layer["norm_a1"](a + cs * self.dropout(a_ctx))
            v = layer["norm_v1"](v + cs * self.dropout(v_ctx))
            a = layer["norm_a2"](a + fs * layer["ffn_a"](a))
            v = layer["norm_v2"](v + fs * layer["ffn_v"](v))
        return v, a


class MAFnetVideoMAEASTHybridCrossAttention(nn.Module):
    def __init__(self, num_classes: int, cfg: ModelConfig):
        super().__init__()
        self.use_film_before_transformer = cfg.use_film_before_transformer
        self.visual_film_audio = FiLM1dVisualToAudio(cfg.visual_embed_dim, cfg.audio_embed_dim, cfg.film_dropout)
        self.visual_proj = DenseProjection(cfg.visual_embed_dim, cfg.hidden_dim)
        self.audio_proj = DenseProjection(cfg.audio_embed_dim, cfg.hidden_dim)
        self.cross_refine = StableCrossAttentionRefinement(
            num_segments=cfg.num_segments, dim=cfg.hidden_dim,
            num_heads=cfg.fusion_num_heads, num_layers=cfg.fusion_num_layers,
            ffn_dim=cfg.fusion_ffn_dim, dropout=cfg.fusion_dropout,
        )
        self.mt_attention = ModalityTemporalAttention(cfg.hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.classifier_dropout),
            nn.Linear(cfg.hidden_dim, num_classes),
        )

    def film_audio(self, visual_seq: torch.Tensor, audio_seq: torch.Tensor) -> torch.Tensor:
        """Audio features after visual FiLM, i.e. the input of audio_proj."""
        if self.use_film_before_transformer:
            return self.visual_film_audio(visual_seq, audio_seq)
        return audio_seq

    def forward(self, visual_seq: torch.Tensor, audio_seq: torch.Tensor) -> torch.Tensor:
        audio_seq = self.film_audio(visual_seq, audio_seq)
        v = self.visual_proj(visual_seq)
        a = self.audio_proj(audio_seq)
        v, a = self.cross_refine(v, a)
        fused, _ = self.mt_attention(v, a)
        return self.classifier(fused)


# ============================================================
# Loading
# ============================================================
def load_mafnet(checkpoint_path: str, device: str = "cpu"):
    """Returns (model in eval mode, idx_to_cat, checkpoint dict)."""
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ck["config"])
    idx_to_cat = {int(k): v for k, v in ck["idx_to_cat"].items()}
    model = MAFnetVideoMAEASTHybridCrossAttention(num_classes=len(idx_to_cat), cfg=cfg)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, idx_to_cat, ck


# ============================================================
# The two BatchNorm layers controlled by the RL agent
# ============================================================
def bn_layer(model: MAFnetVideoMAEASTHybridCrossAttention, modality: str) -> nn.BatchNorm1d:
    return (model.audio_proj if modality == "audio" else model.visual_proj).net[2]


def get_bn_state(model) -> Dict[str, torch.Tensor]:
    """Copy of the running statistics of both BN layers."""
    out = {}
    for m in ("audio", "visual"):
        bn = bn_layer(model, m)
        out[f"{m}_mean"] = bn.running_mean.detach().clone()
        out[f"{m}_var"] = bn.running_var.detach().clone()
    return out


def set_bn_state(model, state: Dict[str, torch.Tensor]) -> None:
    for m in ("audio", "visual"):
        bn = bn_layer(model, m)
        bn.running_mean.copy_(state[f"{m}_mean"])
        bn.running_var.copy_(state[f"{m}_var"])


@torch.no_grad()
def bn_inputs(model, visual_seq: torch.Tensor, audio_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Inputs of the two BN layers for a batch, shape [B*T, 512] each.

    These are the outputs of Linear + ReLU inside each projection.
    Note that the audio BN input depends on the visual features through FiLM.
    """
    a_in = model.film_audio(visual_seq, audio_seq)
    b, t, _ = visual_seq.shape
    v = model.visual_proj.net[1](model.visual_proj.net[0](visual_seq.reshape(b * t, -1)))
    a = model.audio_proj.net[1](model.audio_proj.net[0](a_in.reshape(b * t, -1)))
    return {"visual": v, "audio": a}


@torch.no_grad()
def update_bn(model, visual_seq: torch.Tensor, audio_seq: torch.Tensor, modalities) -> None:
    """Gradient-free running-statistics update, identical to BatchNorm1d in train mode.

    running_mean <- (1 - m) * running_mean + m * batch_mean
    running_var  <- (1 - m) * running_var  + m * batch_var (unbiased)
    Learnable parameters (weight, bias) are not touched.
    """
    if not modalities:
        return
    x = bn_inputs(model, visual_seq, audio_seq)
    for m in modalities:
        bn = bn_layer(model, m)
        mom = bn.momentum if bn.momentum is not None else 0.1
        xb = x[m]
        bn.running_mean.mul_(1 - mom).add_(mom * xb.mean(dim=0))
        bn.running_var.mul_(1 - mom).add_(mom * xb.var(dim=0, unbiased=True))
        bn.num_batches_tracked.add_(1)
