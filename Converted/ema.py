"""
ema.py — Exponential Moving Average for model weights.

Maintains a shadow copy of model parameters updated with an exponential
decay.  The EMA weights are used for evaluation/inference, providing
smoother and more generalisable predictions (typically +1-3% F1).

Usage:
    ema = ModelEMA(model, decay=0.999)

    for epoch in range(epochs):
        train_one_epoch(model, ...)
        ema.update(model)

        # Evaluate with EMA weights
        ema.apply(model)         # swap in EMA weights
        evaluate(model, ...)
        ema.restore(model)       # swap back training weights
"""
from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential Moving Average of model parameters.

    For each parameter θ, the shadow parameter θ_ema is updated as:
        θ_ema = decay * θ_ema + (1 - decay) * θ

    Higher decay ⇒ smoother, slower-moving average (typical: 0.999–0.9999).
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[torch.device] = None,
    ) -> None:
        self.decay = decay
        # Copy all parameters and buffers
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for name, param in model.state_dict().items():
            p = param.clone().detach()
            if device is not None:
                p = p.to(device)
            self.shadow[name] = p

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow params with current model params (only for floating point)."""
        for name, param in model.state_dict().items():
            if name in self.shadow:
                target = self.shadow[name]
                source = param.detach().to(target.device)
                
                if torch.is_floating_point(target):
                    # Average floating point weights
                    target.mul_(self.decay).add_(source, alpha=1.0 - self.decay)
                else:
                    # Copy non-floating point weights (e.g., counters, indices)
                    target.copy_(source)

    def apply(self, model: nn.Module) -> None:
        """Replace model params with EMA shadow params (for evaluation).

        Call ``restore()`` afterwards to go back to training weights.
        """
        self.backup = {
            name: param.clone().detach()
            for name, param in model.state_dict().items()
        }
        model.load_state_dict(self.shadow, strict=False)

    def restore(self, model: nn.Module) -> None:
        """Restore original training weights after ``apply()``."""
        if self.backup:
            model.load_state_dict(self.backup, strict=False)
            self.backup = {}

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return shadow parameters (for checkpointing)."""
        return copy.deepcopy(self.shadow)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load shadow parameters from a checkpoint."""
        self.shadow = {k: v.clone().detach() for k, v in state.items()}


__all__ = ["ModelEMA"]
