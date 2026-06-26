"""Temporal XPINN: 3 subdomains with automatic boundary selection and interface continuity.

Subdomain boundaries are derived from the reference velocity:
  V_max,c = max_{tau < t_c} |V(tau)|
  t_12 = min{tau: V < 0, |V| >= 0.1 * V_max,c}
  t_23 = min{tau: V < 0, |V| >= 0.5 * V_max,c}
  D1 = [0, t_12], D2 = [t_12, t_23], D3 = [t_23, t_c]

Fallback: 5% and 30% quantiles when velocity-based boundaries are degenerate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.pinn.log_radius_pinn import LogRadiusPINN


def compute_subdomain_boundaries(
    tau_ref: np.ndarray,
    V_ref: np.ndarray,
    t_c: float | None = None,
    fallback_quantiles: tuple[float, float] = (0.05, 0.3),
    min_gap_frac: float = 0.05,
) -> tuple[float, float, float]:
    """Return (t_12, t_23, t_end) from reference dynamics.

    Parameters
    ----------
    tau_ref : ndarray
        Nondimensional time points of the reference.
    V_ref : ndarray
        Nondimensional velocity at *tau_ref*.
    t_c : float or None
        Collapse time (tau of first R-min).  None -> use tau_ref[-1].
    fallback_quantiles : (float, float)
        Quantile positions for fallback boundaries.
    min_gap_frac : float
        Minimum gap between t_12 and t_23 as fraction of t_c.
        If gap < min_gap_frac * t_c, fallback is used (default 0.05 = 5 %).

    Returns
    -------
    t_12, t_23, t_end : float
    """
    if t_c is None or t_c <= 0:
        t_c = float(tau_ref[-1])

    mask = tau_ref <= t_c
    tau_pre = tau_ref[mask]
    V_pre = V_ref[mask]

    V_max = float(np.max(np.abs(V_pre)))
    if V_max <= 0:
        return _fallback_boundaries(tau_ref, t_c, fallback_quantiles)

    idx_12 = None
    for i in range(1, len(tau_pre)):
        if V_pre[i] < 0 and abs(V_pre[i]) >= 0.1 * V_max:
            idx_12 = i
            break

    idx_23 = None
    for i in range(1, len(tau_pre)):
        if V_pre[i] < 0 and abs(V_pre[i]) >= 0.5 * V_max:
            idx_23 = i
            break

    t_12 = float(tau_pre[idx_12]) if idx_12 is not None else None
    t_23 = float(tau_pre[idx_23]) if idx_23 is not None else None

    if t_12 is None or t_23 is None or t_23 - t_12 < min_gap_frac * t_c:
        return _fallback_boundaries(tau_ref, t_c, fallback_quantiles)

    return t_12, t_23, t_c


def _fallback_boundaries(
    tau_ref: np.ndarray,
    t_c: float,
    quantiles: tuple[float, float],
) -> tuple[float, float, float]:
    idx = int(np.searchsorted(tau_ref, t_c))
    pre = tau_ref[:max(idx, 1)]
    if len(pre) < 2:
        return 0.3 * t_c, 0.6 * t_c, t_c
    t_12 = float(np.quantile(pre, quantiles[0]))
    t_23 = float(np.quantile(pre, quantiles[1]))
    if t_12 >= t_23:
        t_23 = t_12 + 0.1 * t_c
    if t_23 > t_c:
        t_23 = t_c
    return t_12, t_23, t_c


# ---------------------------------------------------------------------------
# Per-subdomain config schema
# ---------------------------------------------------------------------------
SubdomainConfig = dict[str, Any]
# Expected keys: "hidden_dim" (int), "num_layers" (int),
#                "n_collocation" (int), "lr" (float)


def _resolve_config(raw: list[SubdomainConfig] | None) -> list[SubdomainConfig]:
    """Return a full config list of length 3, filling defaults."""
    defaults: SubdomainConfig = {
        "hidden_dim": 64,
        "num_layers": 4,
        "n_collocation": 200,
        "lr": 1e-3,
    }
    if raw is None:
        return [dict(defaults) for _ in range(3)]
    out = []
    for cfg in raw:
        d = dict(defaults)
        d.update(cfg)
        out.append(d)
    while len(out) < 3:
        out.append(dict(defaults))
    return out[:3]


class TemporalXPINN(torch.nn.Module):
    """XPINN with 3 temporal subdomains and interface continuity.

    Each subdomain has its own LogRadiusPINN and configurable collocation
    density / learning rate.  ``forward(tau)`` automatically routes each
    input point to the correct subdomain model.

    Parameters
    ----------
    subdomain_config : list of dict or None
        Per-subdomain configuration.  Each dict may contain keys
        ``hidden_dim``, ``num_layers``, ``n_collocation``, ``lr``.
        Missing keys fall back to defaults (64, 4, 200, 1e-3).
        If None, all three use defaults.
    boundaries : (float, float, float) or None
        Pre-computed (t_12, t_23, t_end).
    """

    def __init__(
        self,
        subdomain_config: list[SubdomainConfig] | None = None,
        boundaries: tuple[float, float, float] | None = None,
    ):
        super().__init__()
        cfgs = _resolve_config(subdomain_config)
        self.models = torch.nn.ModuleList([
            LogRadiusPINN(c["hidden_dim"], c["num_layers"]) for c in cfgs
        ])
        self.subdomain_configs = cfgs
        self.boundaries: tuple[float, float, float] | None = boundaries

    # ------------------------------------------------------------------
    # Boundary API
    # ------------------------------------------------------------------

    @staticmethod
    def compute_boundaries(
        tau_ref: np.ndarray,
        V_ref: np.ndarray,
        t_c: float | None = None,
    ) -> tuple[float, float, float]:
        return compute_subdomain_boundaries(tau_ref, V_ref, t_c)

    def set_boundaries(self, t_12: float, t_23: float, t_end: float) -> None:
        self.boundaries = (t_12, t_23, t_end)

    # ------------------------------------------------------------------
    # Per-subdomain forward
    # ------------------------------------------------------------------

    def forward_subdomain(self, i: int, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (y, w) for subdomain *i* at *tau*."""
        return self.models[i](tau)

    def compute_r_u_subdomain(
        self, i: int, tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (y, w, r, u) for subdomain *i*."""
        return self.models[i].compute_r_u(tau)

    # ------------------------------------------------------------------
    # Stitched forward (full domain)
    # ------------------------------------------------------------------

    def forward(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass routing each *tau* to its subdomain model.

        Returns (y, w) with the same shape as *tau*.
        """
        if self.boundaries is None:
            return self.models[0](tau)
        t_12, t_23, _ = self.boundaries
        tau_f = tau.flatten()
        y_out = torch.zeros_like(tau_f)
        w_out = torch.zeros_like(tau_f)
        # Subdomain 0: [0, t_12)
        m0 = tau_f < t_12
        if m0.any():
            y0, w0 = self.models[0](tau_f[m0].reshape(-1, 1))
            y_out[m0] = y0.flatten()
            w_out[m0] = w0.flatten()
        # Subdomain 1: [t_12, t_23)
        m1 = (tau_f >= t_12) & (tau_f < t_23)
        if m1.any():
            y1, w1 = self.models[1](tau_f[m1].reshape(-1, 1))
            y_out[m1] = y1.flatten()
            w_out[m1] = w1.flatten()
        # Subdomain 2: [t_23, inf)
        m2 = tau_f >= t_23
        if m2.any():
            y2, w2 = self.models[2](tau_f[m2].reshape(-1, 1))
            y_out[m2] = y2.flatten()
            w_out[m2] = w2.flatten()
        return y_out.reshape(-1, 1), w_out.reshape(-1, 1)

    def compute_r_u(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stitched compute_r_u over the full domain."""
        y, w = self.forward(tau)
        r = torch.exp(y)
        u = r * w
        return y, w, r, u

    # ------------------------------------------------------------------
    # Interface loss
    # ------------------------------------------------------------------

    def interface_loss(
        self, n_points: int = 10, relative: bool = False,
    ) -> torch.Tensor:
        """Continuity loss at the two interfaces.

        If *relative* is True, uses relative mismatch |ri-rj| / max(|ri|,|rj|, eps)
        instead of MSE, which directly targets the gate metric.
        """
        if self.boundaries is None:
            return torch.tensor(0.0, dtype=torch.float64)
        t_12, t_23, _ = self.boundaries
        eps = 1e-10
        loss = torch.tensor(0.0, dtype=torch.float64)
        for b, i, j in [(t_12, 0, 1), (t_23, 1, 2)]:
            tau_b = torch.full((n_points, 1), b, dtype=torch.float64)
            tau_b.requires_grad_(True)
            y_i, w_i = self.models[i](tau_b)
            y_j, w_j = self.models[j](tau_b)
            r_i, u_i = torch.exp(y_i), torch.exp(y_i) * w_i
            r_j, u_j = torch.exp(y_j), torch.exp(y_j) * w_j
            if relative:
                denom_r = torch.maximum(torch.abs(r_i), torch.abs(r_j)).clamp(min=eps)
                denom_u = torch.maximum(torch.abs(u_i), torch.abs(u_j)).clamp(min=eps)
                loss = loss + torch.mean((r_i - r_j).abs() / denom_r + (u_i - u_j).abs() / denom_u)
            else:
                loss = loss + torch.mean((r_i - r_j) ** 2 + (u_i - u_j) ** 2)
        return loss

    # ------------------------------------------------------------------
    # Interface mismatch report
    # ------------------------------------------------------------------

    def interface_mismatch_report(self, n_points: int = 10) -> dict:
        """Relative R and V mismatch at each interface.

        Returns dict::

          {"interface_12": {"R_mismatch_rel": float, "V_mismatch_rel": float},
           "interface_23": {"R_mismatch_rel": float, "V_mismatch_rel": float}}

        Mismatch = |pred_i - pred_j| / max(|pred_i|, |pred_j|, 1e-10).
        """
        if self.boundaries is None:
            return {}
        t_12, t_23, _ = self.boundaries
        report: dict = {}
        for label, b, i, j in [("interface_12", t_12, 0, 1), ("interface_23", t_23, 1, 2)]:
            tau_b = torch.full((n_points, 1), b, dtype=torch.float64)
            with torch.no_grad():
                _, _, r_i, u_i = self.models[i].compute_r_u(tau_b)
                _, _, r_j, u_j = self.models[j].compute_r_u(tau_b)
            ri, rj = r_i.numpy().flatten(), r_j.numpy().flatten()
            ui, uj = u_i.numpy().flatten(), u_j.numpy().flatten()
            denom_r = np.maximum(np.maximum(np.abs(ri), np.abs(rj)), 1e-10)
            denom_u = np.maximum(np.maximum(np.abs(ui), np.abs(uj)), 1e-10)
            r_mismatch = float(np.mean(np.abs(ri - rj) / denom_r))
            u_mismatch = float(np.mean(np.abs(ui - uj) / denom_u))
            report[label] = {"R_mismatch_rel": r_mismatch, "V_mismatch_rel": u_mismatch}
        return report

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_subdomain_range(self, i: int) -> tuple[float, float]:
        if self.boundaries is None:
            return (0.0, 0.0)
        t_12, t_23, t_end = self.boundaries
        ranges = [(0.0, t_12), (t_12, t_23), (t_23, t_end)]
        return ranges[i]

    def get_subdomain_config(self, i: int) -> SubdomainConfig:
        return dict(self.subdomain_configs[i])
