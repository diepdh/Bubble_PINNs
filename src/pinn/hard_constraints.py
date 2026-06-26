"""Hard constraint wrappers for PINN initial conditions."""

from __future__ import annotations

import torch


class HardICWrapper(torch.nn.Module):
    """Enforces r(0)=1, u(0)=0 via construction:
    r(tau) = 1 + tau^2 * N_r(tau)
    u(tau) = tau * N_u(tau)
    """

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(tau)
        N_r = out[..., 0:1]
        N_u = out[..., 1:2]
        r = 1.0 + tau ** 2 * N_r
        u = tau * N_u
        return r, u
