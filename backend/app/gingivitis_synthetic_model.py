"""Shared architecture for the synthetic gingivitis education generator."""
from __future__ import annotations

import torch
from torch import nn


class ScenarioGenerator(nn.Module):
    """Small residual U-Net constrained to preserve the input image."""

    def __init__(self) -> None:
        super().__init__()
        self.down1 = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.down2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.down3 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())
        self.up2 = nn.Sequential(nn.ConvTranspose2d(128, 64, 2, stride=2), nn.ReLU())
        self.decode2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU())
        self.decode1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 3, 1))

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        original = tensor[:, :3]
        one = self.down1(tensor)
        two = self.down2(one)
        three = self.down3(two)
        two = self.decode2(torch.cat([self.up2(three), two], dim=1))
        one = self.decode1(torch.cat([self.up1(two), one], dim=1))
        return torch.clamp(original + 0.30 * torch.tanh(one), 0.0, 1.0)
