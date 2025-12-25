"""
Exponential Moving Average (EMA) for model weights.

Maintains a moving average of model parameters for more stable inference.
"""

import copy
from typing import Optional

import torch
import torch.nn as nn


class EMAModel:
    """
    Exponential Moving Average of model parameters.

    Maintains shadow copies of model parameters that are updated
    with exponential moving average during training.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 0,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            model: Model to track
            decay: EMA decay rate (higher = slower updates)
            update_after_step: Start EMA updates after this many steps
            device: Device for shadow parameters
        """
        self.decay = decay
        self.update_after_step = update_after_step
        self.step = 0

        # Create shadow copy of parameters
        self.shadow = {}
        self.original = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                if device is not None:
                    self.shadow[name] = param.data.clone().to(device)
                else:
                    self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        """
        Update shadow parameters with EMA.

        Args:
            model: Model with updated parameters
        """
        self.step += 1

        if self.step <= self.update_after_step:
            # Just copy parameters during warmup
            for name, param in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].copy_(param.data)
            return

        # Compute dynamic decay (can be useful for early training)
        # Using constant decay for simplicity
        decay = self.decay

        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(param.data, 1 - decay)

    def apply_shadow(self, model: nn.Module):
        """
        Apply shadow parameters to model.

        Saves original parameters for later restoration.

        Args:
            model: Model to apply shadow parameters to
        """
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.original[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        """
        Restore original parameters to model.

        Args:
            model: Model to restore parameters to
        """
        for name, param in model.named_parameters():
            if name in self.original:
                param.data.copy_(self.original[name])
        self.original = {}

    def state_dict(self) -> dict:
        """Get state dict for saving."""
        return {
            "shadow": self.shadow,
            "decay": self.decay,
            "step": self.step,
            "update_after_step": self.update_after_step,
        }

    def load_state_dict(self, state_dict: dict):
        """Load state dict."""
        self.shadow = state_dict["shadow"]
        self.decay = state_dict["decay"]
        self.step = state_dict["step"]
        self.update_after_step = state_dict["update_after_step"]

    def to(self, device: torch.device):
        """Move shadow parameters to device."""
        for name in self.shadow:
            self.shadow[name] = self.shadow[name].to(device)
        return self

    def copy_to(self, model: nn.Module):
        """
        Copy shadow parameters to model without saving originals.

        Use this for creating an inference model with EMA weights.
        """
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


def create_ema_model(
    model: nn.Module,
    config,
) -> Optional[EMAModel]:
    """
    Create EMA model from config.

    Args:
        model: Model to track
        config: Model configuration with ema settings

    Returns:
        EMAModel if enabled, None otherwise
    """
    ema_cfg = config.get("ema", {})

    if not ema_cfg.get("enabled", True):
        return None

    return EMAModel(
        model,
        decay=ema_cfg.get("decay", 0.9999),
        update_after_step=ema_cfg.get("update_after_step", 100),
    )
