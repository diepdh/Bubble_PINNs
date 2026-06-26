"""Vanilla PINN baseline — MLP with tanh, float64."""

from __future__ import annotations

import torch


class MLP(torch.nn.Module):
    def __init__(
        self,
        in_dim: int = 1,
        out_dim: int = 2,
        hidden_dim: int = 64,
        num_layers: int = 4,
    ):
        super().__init__()
        layers = []
        prev = in_dim
        for _ in range(num_layers - 1):
            layers.append(torch.nn.Linear(prev, hidden_dim, dtype=torch.float64))
            layers.append(torch.nn.Tanh())
            prev = hidden_dim
        layers.append(torch.nn.Linear(prev, out_dim, dtype=torch.float64))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VanillaPINN(torch.nn.Module):
    """Vanilla PINN: MLP(tau) → r(tau), u(tau). Supports soft/hard IC."""

    def __init__(self, hard_ic: bool = False, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.hard_ic = hard_ic
        self.mlp = MLP(in_dim=1, out_dim=2, hidden_dim=hidden_dim, num_layers=num_layers)

    def forward(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(tau)
        r = out[..., 0:1]
        u = out[..., 1:2]
        if self.hard_ic:
            r = 1.0 + tau ** 2 * r
            u = tau * u
        return r, u


def soft_ic_loss(r_pred: torch.Tensor, u_pred: torch.Tensor, lambda_ic: float = 10.0) -> torch.Tensor:
    return lambda_ic * ((r_pred[0] - 1.0) ** 2 + u_pred[0] ** 2)
