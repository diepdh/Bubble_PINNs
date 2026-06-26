"""Log-radius PINN with hard IC and residual normalization.

Physics derivation (nondimensional RP via log-transform):
  r = exp(y),  u = r*w = exp(y)*w
  f1 = dy/dtau - w = 0
  f2 = dw/dtau - G(y,w,tau) = 0
  G(y,w,tau) = p_balance * exp(-2y) - 2.5*w²
  p_balance = p_g_nd - p_inf_nd - surface_coeff/r - viscous_coeff*w
"""

from __future__ import annotations

import torch

from src.physics.nondimensional_rp import (
    dimensional_to_nondimensional_params,
)
from src.pinn.vanilla import MLP


def _tensor_gas_pressure_nd(r: torch.Tensor, ndparams: dict) -> torch.Tensor:
    p0_over_pref = float(ndparams["p0_over_pref"])
    surface_coeff = float(ndparams.get("surface_coeff", 0.0))
    k = float(ndparams["k"])
    return (p0_over_pref + surface_coeff) * r ** (-3.0 * k)


def _tensor_pressure_at_tau(tau: torch.Tensor, ndparams: dict) -> torch.Tensor:
    patm_over_pref = float(ndparams["patm_over_pref"])
    epsilon = float(ndparams.get("epsilon", 0.0))
    frequency_ratio = float(ndparams.get("frequency_ratio", 1.0))
    return patm_over_pref * (1.0 - epsilon * torch.sin(frequency_ratio * tau))


# Characteristic magnitudes for residual normalization (constants, not pointwise).
# f1 = dy/dtau - w: typical magnitude ~1 for y and w in log-space.
# f2 = dw/dtau - G: typical magnitude derived from RP balance terms ~1e0 to 1e2.
_F1_CHAR = 1.0
_F2_CHAR = 10.0


def compute_G(y: torch.Tensor, w: torch.Tensor, tau: torch.Tensor, ndparams: dict) -> torch.Tensor:
    r = torch.exp(y)
    surface_coeff = float(ndparams.get("surface_coeff", 0.0))
    viscous_coeff = float(ndparams.get("viscous_coeff", 0.0))

    p_g = _tensor_gas_pressure_nd(r, ndparams)
    p_inf = _tensor_pressure_at_tau(tau, ndparams)
    p_balance = p_g - p_inf - surface_coeff / r - viscous_coeff * w
    G = p_balance * torch.exp(-2.0 * y) - 2.5 * w ** 2
    return G


class LogRadiusPINN(torch.nn.Module):
    """PINN with log-radius transform: outputs y(tau), w(tau).
    Hard IC: y(0)=0, w(0)=0 → r(0)=1, u(0)=0.
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        self.mlp = MLP(in_dim=1, out_dim=2, hidden_dim=hidden_dim, num_layers=num_layers)

    def forward(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mlp(tau)
        y = tau * out[..., 0:1]
        w = tau * out[..., 1:2]
        return y, w

    def compute_r_u(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y, w = self.forward(tau)
        r = torch.exp(y)
        u = r * w
        return y, w, r, u


def log_radius_physics_loss(
    model: LogRadiusPINN,
    tau: torch.Tensor,
    ndparams: dict,
    lambda_phys: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    tau.requires_grad_(True)
    y, w = model(tau)

    dy_dtau = torch.autograd.grad(y, tau, grad_outputs=torch.ones_like(y), create_graph=True)[0]
    dw_dtau = torch.autograd.grad(w, tau, grad_outputs=torch.ones_like(w), create_graph=True)[0]

    f1 = (dy_dtau - w) / _F1_CHAR
    G = compute_G(y, w, tau, ndparams)
    f2 = (dw_dtau - G) / _F2_CHAR

    loss = lambda_phys * (torch.mean(f1 ** 2) + torch.mean(f2 ** 2))

    info = {
        "f1_max": float(torch.max(torch.abs(f1)).detach()),
        "f2_max": float(torch.max(torch.abs(f2)).detach()),
        "f1_mean": float(torch.mean(f1 ** 2).detach()),
        "f2_mean": float(torch.mean(f2 ** 2).detach()),
    }
    return loss, info
