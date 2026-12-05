"""A small CNN used for the real MNIST training run."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Two conv blocks + classifier. ~29k parameters, CPU friendly."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 5, padding=2)
        self.conv2 = nn.Conv2d(8, 16, 5, padding=2)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_model(seed: int) -> SmallCNN:
    """Deterministic initialisation: same seed -> same initial parameters."""
    torch.manual_seed(int(seed))
    model = SmallCNN()
    return model


def param_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Detached float32 CPU copies, keyed by parameter name."""
    return {name: p.detach().to("cpu").clone() for name, p in model.named_parameters()}
