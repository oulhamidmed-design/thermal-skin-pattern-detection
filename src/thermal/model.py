"""A compact CNN for 128x128 thermograms (~0.3 M parameters: trains in minutes on a CPU)."""

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ThermalCNN(nn.Module):
    def __init__(self, n_classes: int = 4, in_channels: int = 3, width: int = 16, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, width),  # 128 -> 64
            conv_block(width, width * 2),  # 64 -> 32
            conv_block(width * 2, width * 4),  # 32 -> 16
            conv_block(width * 4, width * 8),  # 16 -> 8  (last conv block: used by Grad-CAM)
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 8, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
