"""
band_power_features.py — Frequency-domain feature extraction for EEG.

Extracts per-channel band-power in the canonical EEG frequency bands
that are most discriminative for motor imagery:
    θ (4-8 Hz), α (8-13 Hz), μ (8-12 Hz), β (13-30 Hz), γ (30-45 Hz)

This produces a compact (Channels × N_bands) feature tensor per trial,
which can be used as an alternative or supplementary input to the
Transformer.

Motor imagery is primarily detected via ERD/ERS in the mu and beta
rhythms over the sensorimotor cortex (C3, Cz, C4).  By pre-computing
band powers, the model receives features that are already
discriminative, reducing the burden on the convolutional front-end.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# Canonical EEG frequency bands (Hz)
DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "mu":    (8.0, 12.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def compute_band_powers(
    x: torch.Tensor,
    fs: float = 200.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> torch.Tensor:
    """Compute average band power per channel via Welch-like FFT approach.

    Args:
        x:     (batch, channels, time)  or  (channels, time) — raw EEG signal
        fs:    Sampling frequency in Hz (default 200 for MI3)
        bands: Dict mapping band name → (low_hz, high_hz)

    Returns:
        (batch, channels, n_bands)  or  (channels, n_bands) tensor of
        log-normalised band powers.
    """
    if bands is None:
        bands = DEFAULT_BANDS

    squeeze = False
    if x.dim() == 2:
        x = x.unsqueeze(0)
        squeeze = True

    B, C, T = x.shape

    # FFT along time axis
    X_fft = torch.fft.rfft(x, dim=-1)
    psd = (X_fft.abs() ** 2) / T  # Power spectral density

    # Frequency resolution
    freqs = torch.fft.rfftfreq(T, d=1.0 / fs).to(x.device)  # (n_freq,)

    band_powers = []
    for band_name, (f_low, f_high) in bands.items():
        mask = (freqs >= f_low) & (freqs < f_high)
        if mask.any():
            bp = psd[:, :, mask].mean(dim=-1)  # (B, C)
        else:
            bp = torch.zeros(B, C, device=x.device, dtype=x.dtype)
        band_powers.append(bp)

    # Stack → (B, C, n_bands) and apply log transform for stability
    out = torch.stack(band_powers, dim=-1)
    out = torch.log1p(out)  # log(1+x) avoids log(0)

    if squeeze:
        out = out.squeeze(0)
    return out


class BandPowerModule(nn.Module):
    """Differentiable band-power feature extractor (no learnable params).

    Wraps ``compute_band_powers`` as an ``nn.Module`` so it can be
    composed with the main model.  The output shape is:
        (batch, channels, n_bands)
    which can be reshaped to (batch, channels * n_bands) for a
    classifier, or concatenated with the raw Transformer embeddings.
    """

    def __init__(
        self,
        fs: float = 200.0,
        bands: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        super().__init__()
        self.fs = fs
        self.bands = bands or DEFAULT_BANDS

    @property
    def n_bands(self) -> int:
        return len(self.bands)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, time) → (batch, channels, n_bands)"""
        return compute_band_powers(x, fs=self.fs, bands=self.bands)


class BandPowerFusionHead(nn.Module):
    """Fuses Transformer embeddings with band-power features.

    Takes:
        - transformer_out: (batch, d_model)   — pooled Transformer output
        - raw_eeg:         (batch, C, T)      — original EEG for band extraction

    Produces fused features of size (d_model + C * n_bands) compressed
    through a small MLP to the final classification dim.
    """

    def __init__(
        self,
        d_model: int,
        n_channels: int,
        n_bands: int = 5,
        num_classes: int = 3,
        dropout: float = 0.1,
        fs: float = 200.0,
        bands: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        super().__init__()
        self.band_power = BandPowerModule(fs=fs, bands=bands)
        n_bands_actual = self.band_power.n_bands

        bp_dim = n_channels * n_bands_actual
        fused_dim = d_model + bp_dim

        self.fusion = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(
        self, transformer_out: torch.Tensor, raw_eeg: torch.Tensor
    ) -> torch.Tensor:
        bp = self.band_power(raw_eeg)       # (B, C, n_bands)
        bp_flat = bp.reshape(bp.size(0), -1).to(dtype=transformer_out.dtype)
        fused = torch.cat([transformer_out, bp_flat], dim=-1)
        return self.fusion(fused)


__all__ = [
    "DEFAULT_BANDS",
    "compute_band_powers",
    "BandPowerModule",
    "BandPowerFusionHead",
]
