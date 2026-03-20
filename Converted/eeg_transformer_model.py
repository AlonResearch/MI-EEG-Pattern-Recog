from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eeg_transformer_config import NotebookConfig
from .eeg_transformer_console import print_vram_usage
from .band_power_features import BandPowerFusionHead

try:
    import transformer_engine.pytorch as te
    TE_AVAILABLE = True
except Exception:
    te = None  # type: ignore[assignment]
    TE_AVAILABLE = False


def _linear(in_features: int, out_features: int, bias: bool = True, device: Optional[torch.device] = None):
    if TE_AVAILABLE and device is not None and device.type == "cuda":
        return te.Linear(in_features, out_features, bias=bias, device=device)
    return nn.Linear(in_features, out_features, bias=bias)


def _layer_norm(normalized_shape: int, eps: float = 1e-5, device: Optional[torch.device] = None):
    if TE_AVAILABLE and device is not None and device.type == "cuda":
        return te.LayerNorm(normalized_shape, eps=eps, device=device)
    return nn.LayerNorm(normalized_shape, eps=eps)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE)."""
    def __init__(self, dim: int, max_len: int = 5000, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_len = max_len
        self.dim = dim
        self._cache_cos_sin(max_len, torch.device("cpu"))

    def _cache_cos_sin(self, seq_len: int, device: torch.device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.cos_cached.shape[2]:  # type: ignore
            self._cache_cos_sin(seq_len, x.device)
        return (
            self.cos_cached[:, :, :seq_len, :].to(x.dtype),  # type: ignore
            self.sin_cached[:, :, :seq_len, :].to(x.dtype),  # type: ignore
        )

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q_rope = (q * cos) + (rotate_half(q) * sin)
    k_rope = (k * cos) + (rotate_half(k) * sin)
    return q_rope, k_rope


class MultiHeadAttentionWithWeights(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead

        self.W_q = _linear(d_model, d_model, device=device)
        self.W_k = _linear(d_model, d_model, device=device)
        self.W_v = _linear(d_model, d_model, device=device)
        self.W_o = _linear(d_model, d_model, device=device)

        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)
        self.attention_weights: Optional[torch.Tensor] = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ):
        batch_size, seq_len, _ = query.size()

        Q = self.W_q(query).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)

        if mask is not None and isinstance(mask, tuple) and len(mask) == 2:
            cos, sin = mask
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
            actual_mask = None
        else:
            actual_mask = mask

        if not need_weights:
            context = F.scaled_dot_product_attention(
                Q, K, V,
                attn_mask=actual_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
            self.attention_weights = None
        else:
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float("-inf"))

            attn_weights = F.softmax(scores, dim=-1)
            self.attention_weights = attn_weights.detach()

            attn_weights = self.dropout(attn_weights)
            context = torch.matmul(attn_weights, V)

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(context)
        return output, self.attention_weights


class TransformerEncoderLayerWithAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        drop_path_prob: float = 0.0,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttentionWithWeights(d_model, nhead, dropout, device=device)
        self.ffn = nn.Sequential(
            _linear(d_model, dim_feedforward, device=device),
            nn.GELU(),
            nn.Dropout(dropout),
            _linear(dim_feedforward, d_model, device=device),
            nn.Dropout(dropout),
        )
        self.norm1 = _layer_norm(d_model, device=device)
        self.norm2 = _layer_norm(d_model, device=device)
        self.dropout = nn.Dropout(dropout)

        self.drop_path_prob = drop_path_prob
        self.attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, need_weights: bool = False) -> torch.Tensor:
        # --- Pre-Norm Architecture ---
        residual = x
        x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(x, x, x, mask, need_weights=need_weights)
        self.attention_weights = attn_weights

        x = residual + self.dropout(attn_out)

        residual = x
        x = self.norm2(x)
        ffn_out = self.ffn(x)

        # NOTE: ffn already contains 2x Dropout layers internally;
        # the old code applied a THIRD self.dropout() here, causing
        # effective retention ≈ (1-p)^3. Removed to fix over-suppression.
        if self.training and random.random() < self.drop_path_prob:
            ffn_out = torch.zeros_like(ffn_out)

        x = residual + ffn_out
        return x


class AttentionPool(nn.Module):
    """Learnable attention pooling — weights each token by importance before aggregation."""
    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        weights = F.softmax(self.attn(x), dim=1)  # (batch, seq_len, 1)
        return (x * weights).sum(dim=1)  # (batch, d_model)


class EEGTransformerWithAttention(nn.Module):
    def __init__(self, cfg: NotebookConfig, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.num_layers = cfg.num_layers
        self.channels = cfg.channels
        self.hierarchical = cfg.hierarchical

        # === Multi-Scale Convolutional Front-End ===
        _mid = 128  # intermediate channel width

        # Stage 1: Spatial Filter (learn inter-channel mixing)
        self.spatial_filter = nn.Sequential(
            nn.Conv1d(cfg.channels, _mid, kernel_size=1, device=device),
            nn.BatchNorm1d(_mid, device=device),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Stage 2: Multi-Scale Temporal Patching
        # Branch A — small kernel (16) for fast rhythms (beta 13-30Hz, gamma)
        #   output = (800 + 2*4 - 16) / 16 + 1 = 50 tokens
        self.patch_branch_fast = nn.Sequential(
            nn.Conv1d(_mid, _mid // 2, kernel_size=16, stride=16, padding=4, device=device),
            nn.BatchNorm1d(_mid // 2, device=device),
            nn.GELU(),
        )
        # Branch B — large kernel (48) for slow rhythms (mu 8-12Hz, alpha, theta)
        #   output = (800 + 2*16 - 48) / 16 + 1 = 50 tokens
        self.patch_branch_slow = nn.Sequential(
            nn.Conv1d(_mid, _mid // 2, kernel_size=48, stride=16, padding=16, device=device),
            nn.BatchNorm1d(_mid // 2, device=device),
            nn.GELU(),
        )
        # Merge: concat along channel dim (_mid//2 + _mid//2 = _mid), then mix
        self.patch_merge = nn.Sequential(
            nn.Conv1d(_mid, _mid, kernel_size=1, device=device),
            nn.BatchNorm1d(_mid, device=device),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Stage 3: Project to d_model
        self.d_model_projection = nn.Sequential(
            nn.Conv1d(_mid, cfg.d_model, kernel_size=1, device=device),
            nn.GELU(),
        )

        self.rope = RotaryEmbedding(cfg.d_model // cfg.nhead, max_len=5000)

        # Progressive drop path (deeper layers → higher drop rate)
        drop_path_rates = [x.item() for x in torch.linspace(0, 0.2, cfg.num_layers)]

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayerWithAttention(
                    cfg.d_model,
                    cfg.nhead,
                    cfg.dim_feedforward,
                    cfg.dropout,
                    drop_path_prob=drop_path_rates[i],
                    device=device,
                )
                for i in range(cfg.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(cfg.d_model, device=device)

        # Attention-based pooling + double classifier head (Hierarchical)
        self.attention_pool = AttentionPool(cfg.d_model)

        # Band-power fusion flag
        self.use_band_power_fusion = getattr(cfg, "use_band_power_fusion", False)
        
        # Deep feature extractor for heads
        self.classifier_feat = nn.Sequential(
            nn.LayerNorm(cfg.d_model, device=device),
            nn.Linear(cfg.d_model, cfg.d_model // 2, device=device),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, cfg.d_model // 4, device=device),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        
        if self.hierarchical:
            # Head 1: Rest (0) vs Task (1)
            self.head_binary = nn.Linear(cfg.d_model // 4, 2, device=device)
            # Head 2: Elbow (0) vs Hand (1)
            self.head_action = nn.Linear(cfg.d_model // 4, 2, device=device)
        elif self.use_band_power_fusion:
            # Replace flat classifier with fusion head that combines
            # Transformer features + FFT band-power in θ/α/μ/β/γ
            self.classifier_fusion = BandPowerFusionHead(
                d_model=cfg.d_model // 4,   # input from classifier_feat
                n_channels=cfg.channels,
                num_classes=cfg.num_classes,
                dropout=cfg.dropout,
                fs=float(getattr(cfg, "preferred_sampling_rate_hz", 200)),
            )
        else:
            self.classifier_final = nn.Linear(cfg.d_model // 4, cfg.num_classes, device=device)

        self.attention_maps: List[torch.Tensor] = []
        self._raw_input: Optional[torch.Tensor] = None
        self._init_weights()

    def _init_weights(self) -> None:
        """Standard Transformer weight initialization."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) or (TE_AVAILABLE and isinstance(m, te.Linear)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)) or (TE_AVAILABLE and isinstance(m, te.LayerNorm)):
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="linear")

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (batch, channels, length)

        # Keep raw input for band-power fusion (no extra VRAM — just a ref)
        raw_input = x if self.use_band_power_fusion else None

        # Stage 1: Spatial Filter
        x = self.spatial_filter(x)

        # Stage 2: Multi-Scale Temporal Patching
        x_fast = self.patch_branch_fast(x)   # (B, mid//2, ~50)
        x_slow = self.patch_branch_slow(x)   # (B, mid//2, ~50)
        # Align lengths (may differ by ±1 due to padding)
        min_len = min(x_fast.size(-1), x_slow.size(-1))
        x = torch.cat([x_fast[..., :min_len], x_slow[..., :min_len]], dim=1)
        x = self.patch_merge(x)

        # Stage 3: Project to d_model
        x = self.d_model_projection(x)

        # Permute to Transformer format: (batch, seq_len, d_model)
        x = x.permute(0, 2, 1)

        # RoPE: precompute cos/sin for current sequence (seq_len=50)
        cos, sin = self.rope(x, x.size(1))

        self.attention_maps = []
        for i, layer in enumerate(self.encoder_layers):
            x = layer(x, mask=(cos, sin), need_weights=return_attention)
            if return_attention:
                self.attention_maps.append(layer.attention_weights)

        # Final norm (required for Pre-Norm architecture)
        x = self.final_norm(x)

        # Attention pooling: learns which tokens matter most
        x = self.attention_pool(x)

        feat = self.classifier_feat(x)
        
        if self.hierarchical:
            logits_binary = self.head_binary(feat)
            logits_action = self.head_action(feat)
            logits = (logits_binary, logits_action)
        elif self.use_band_power_fusion:
            # Fuse Transformer output with FFT band-power features
            logits = self.classifier_fusion(feat, raw_input)
        else:
            logits = self.classifier_final(feat)

        if return_attention:
            return logits, self.attention_maps
        return logits


def build_model_from_config(cfg: NotebookConfig, device: torch.device) -> EEGTransformerWithAttention:
    model = EEGTransformerWithAttention(cfg, device=device).to(device)
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    print_vram_usage("Model Parameters", param_size)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    C_RST = "\033[0m"; C_CYN = "\033[96m"; C_YLW = "\033[93m"; C_GRN = "\033[92m"; C_MAG = "\033[95m"

    print(
        f"Model initialized ({C_GRN}optimized{C_RST}): "
        f"{C_CYN}d_model={cfg.d_model}{C_RST}, {C_YLW}nhead={cfg.nhead}{C_RST}, "
        f"{C_MAG}layers={cfg.num_layers}{C_RST}, {C_CYN}dim_ff={cfg.dim_feedforward}{C_RST}, "
        f"params_total={C_YLW}{total_params:,}{C_RST}, params_trainable={C_GRN}{trainable_params:,}{C_RST}"
    )
    return model


__all__ = [
    "EEGTransformerWithAttention",
    "build_model_from_config",
]
