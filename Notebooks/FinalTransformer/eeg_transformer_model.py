from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eeg_transformer_config import NotebookConfig

try:
    import transformer_engine.pytorch as te
    TE_AVAILABLE = True
except Exception:
    te = None  # type: ignore[assignment]
    TE_AVAILABLE = False

# Usar camadas do Transformer Engine quando disponível (FP8 + menos VRAM)
def _linear(in_features: int, out_features: int, bias: bool = True, device: Optional[torch.device] = None):
    if TE_AVAILABLE and device is not None and device.type == "cuda":
        return te.Linear(in_features, out_features, bias=bias, device=device)
    return nn.Linear(in_features, out_features, bias=bias)


def _layer_norm(normalized_shape: int, eps: float = 1e-5, device: Optional[torch.device] = None):
    if TE_AVAILABLE and device is not None and device.type == "cuda":
        return te.LayerNorm(normalized_shape, eps=eps, device=device)
    return nn.LayerNorm(normalized_shape, eps=eps)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len
        self.position_embeddings = nn.Embedding(max_len, d_model)

        self.register_buffer(
            "positions",
            torch.arange(max_len).unsqueeze(0),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")

        pos_emb = self.position_embeddings(self.positions[:, :seq_len])
        x = x + pos_emb
        return self.dropout(x)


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

        # Escudo de Precisão: scores de atenção podem facilmente estourar os 448 do FP8 (E4M3).
        # Forçamos o cálculo em FP32 para segurança numérica máxima e compatibilidade.
        dtype_attn = torch.float32
        Q, K, V = Q.to(dtype_attn), K.to(dtype_attn), V.to(dtype_attn)

        if not need_weights:
            context = F.scaled_dot_product_attention(
                Q,
                K,
                V,
                attn_mask=mask,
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
        # Cast de volta para o dtype original para satisfazer o check de pesos do TE Linear
        output = self.W_o(context.to(query.dtype))
        return output, self.attention_weights


class TransformerEncoderLayerWithAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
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
        self.attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, need_weights: bool = False) -> torch.Tensor:
        # --- Pre-Norm Architecture ---
        # 1. Self-Attention Path
        residual = x
        x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(x, x, x, mask, need_weights=need_weights)
        self.attention_weights = attn_weights
        
        # Residual em FP32 para evitar overflow de 448 (FP8 range)
        dtype_orig = x.dtype
        x = (residual.to(torch.float32) + self.dropout(attn_out).to(torch.float32)).to(dtype_orig)

        # 2. FFN Path
        residual = x
        x = self.norm2(x)
        ffn_out = self.ffn(x)
        
        # Residual em FP32
        x = (residual.to(torch.float32) + ffn_out.to(torch.float32)).to(dtype_orig)
        return x


def _fp8_pad_size(size: int) -> int:
    """Mínimo múltiplo de 16 >= size (exigência do TE para FP8)."""
    return ((size + 15) // 16) * 16


class EEGTransformerWithAttention(nn.Module):
    def __init__(self, cfg: NotebookConfig, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.num_layers = cfg.num_layers
        self.channels = cfg.channels
        # TE/FP8 exige última dimensão múltiplo de 16; pad canais 62 -> 64
        self.input_channels_padded = _fp8_pad_size(cfg.channels)

        # Projeção linear: canais (padded) -> d_model
        # Adicionado LayerNorm na entrada para estabilizar sinais EEG antes do FP8
        self.input_norm = _layer_norm(self.input_channels_padded, device=device)
        self.input_proj = _linear(self.input_channels_padded, cfg.d_model, device=device)

        self.pos_encoder = PositionalEncoding(cfg.d_model, max_len=5000, dropout=cfg.dropout)

        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayerWithAttention(
                    cfg.d_model,
                    cfg.nhead,
                    cfg.dim_feedforward,
                    cfg.dropout,
                    device=device,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        
        # No Pre-Norm, precisamos de uma normalização final após o último bloco
        # antes do pooling e classificador.
        self.final_norm = nn.LayerNorm(cfg.d_model, device=device)

        # Classifier Head: sempre em alta precisão (nn.Linear/nn.LayerNorm) 
        # para garantir "precissão no loss" e evitar NaNs na camada final.
        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.d_model, device=device),
            nn.Linear(cfg.d_model, cfg.d_model // 2, device=device),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, cfg.num_classes, device=device),
        )

        self.attention_maps: List[torch.Tensor] = []
        self._init_weights()

    def _init_weights(self) -> None:
        """Inicialização standard de Transformers (distribuição normal com std=0.02)."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) or (TE_AVAILABLE and isinstance(m, te.Linear)):
                # Normal(0, 0.02) é crucial para estabilidade inicial em Transformers
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm) or (TE_AVAILABLE and isinstance(m, te.LayerNorm)):
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (batch, channels, length) -> (batch, length, channels)
        x = x.permute(0, 2, 1)
        # Pad última dim para múltiplo de 16 (exigência FP8 do TE)
        if x.size(-1) < self.input_channels_padded:
            x = F.pad(x, (0, self.input_channels_padded - x.size(-1)), value=0.0)
        
        # Normalização de entrada para manter dados no range estável do FP8
        x = self.input_norm(x)
        # Clamping defensivo: artefatos de EEG podem gerar picos que matam o FP8
        x = torch.clamp(x, -20.0, 20.0)
        
        # Projeção (canais padded) -> d_model
        x = self.input_proj(x)
        x = self.pos_encoder(x)

        self.attention_maps = []
        for i, layer in enumerate(self.encoder_layers):
            x = layer(x, need_weights=return_attention)
            if return_attention:
                self.attention_maps.append(layer.attention_weights)

        # Normalização final (obrigatória para Pre-Norm)
        x = self.final_norm(x)
        x = x.mean(dim=1)
        logits = self.classifier(x)

        if return_attention:
            return logits, self.attention_maps
        return logits


def build_model_from_config(cfg: NotebookConfig, device: torch.device) -> EEGTransformerWithAttention:
    model = EEGTransformerWithAttention(cfg, device=device).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    te_used = TE_AVAILABLE and device.type == "cuda"
    print(
        f"Model initialized (optimized): d_model={cfg.d_model}, nhead={cfg.nhead}, "
        f"layers={cfg.num_layers}, dim_ff={cfg.dim_feedforward}, "
        f"params_total={total_params:,}, params_trainable={trainable_params:,}"
    )
    if te_used:
        print("Transformer Engine layers (te.Linear / te.LayerNorm) enabled for FP8 and lower VRAM.")
    return model


__all__ = [
    "EEGTransformerWithAttention",
    "build_model_from_config",
]

