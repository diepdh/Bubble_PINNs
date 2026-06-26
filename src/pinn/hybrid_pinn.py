"""Hybrid PINN — extends FullPurePINN with sparse numerical anchor losses.

4 anchor placement strategies: uniform, collapse_focused, interface_focused,
active_learning.  Configurable anchor count and loss weight.

Results under results/hybrid_pinn/ separated from pure PINN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.pinn.full_pure_pinn import FullPurePINN


def _place_uniform(tau, R, V, n):
    idx = np.round(np.linspace(0, len(tau) - 1, n)).astype(int)
    return tau[idx], R[idx], V[idx]


def _place_collapse(tau, R, V, n, t_c, frac=0.15):
    n_cw = max(1, int(n * 0.6))
    n_rest = n - n_cw
    half = frac * max(t_c, 1.0)
    cw = np.abs(tau - t_c) < half
    cw_i = np.where(cw)[0]
    if len(cw_i) > n_cw:
        cw_i = cw_i[np.round(np.linspace(0, len(cw_i) - 1, n_cw)).astype(int)]
    rest = ~cw
    rest_i = np.where(rest)[0]
    if n_rest > 0 and len(rest_i) > 0:
        rest_i = rest_i[np.round(np.linspace(0, len(rest_i) - 1, n_rest)).astype(int)]
        final = np.sort(np.concatenate([cw_i, rest_i]))
    else:
        final = np.sort(cw_i)
    return tau[final], R[final], V[final]


def _place_interface(tau, R, V, n, t_12, t_23, t_end):
    eps = 0.05 * t_end
    mask = np.zeros_like(tau, dtype=bool)
    for it in [t_12, t_23, 0.0, t_end]:
        mask |= np.abs(tau - it) < eps
    if mask.sum() < n:
        return _place_uniform(tau, R, V, n)
    idx = np.where(mask)[0]
    idx = np.sort(np.random.choice(idx, size=min(n, len(idx)), replace=False))
    return tau[idx], R[idx], V[idx]


def _place_active(tau, R, V, n, model):
    if n <= 0:
        return np.array([]), np.array([]), np.array([])
    pred = model.predict(tau)
    err = np.abs(pred["R"] - R) + np.abs(pred["V"] - V)
    idx = np.argpartition(-err, min(n - 1, len(err) - 1))[:n]
    idx = np.sort(idx)
    return tau[idx], R[idx], V[idx]


PLACEMENT_STRATEGIES = {
    "uniform": _place_uniform,
    "collapse_focused": _place_collapse,
    "interface_focused": _place_interface,
    "active_learning": _place_active,
}


class HybridPINN(FullPurePINN):
    def __init__(
        self,
        ndparams: dict,
        tau_end: float,
        n_anchors: int = 5,
        anchor_placement: str = "collapse_focused",
        lambda_anchor: float = 1.0,
        anchors: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        **kwargs,
    ):
        super().__init__(ndparams=ndparams, tau_end=tau_end, **kwargs)
        self.n_anchors = n_anchors
        self.anchor_placement = anchor_placement
        self.lambda_anchor = lambda_anchor
        self._anchors = anchors
        self._anchors_computed = anchors is not None

    def place_anchors(self, ref_data: dict):
        if self._anchors_computed:
            return
        tau = ref_data["tau"]
        R = ref_data["R"]
        V = ref_data["V"]
        t_c = ref_data.get("t_c", float(tau[-1]))
        t_end = float(tau[-1])

        strat = self.anchor_placement
        if strat == "collapse_focused":
            self._anchors = _place_collapse(tau, R, V, self.n_anchors, t_c)
        elif strat == "interface_focused":
            t_12 = self.boundaries[0] if self.boundaries else t_c * 0.3
            t_23 = self.boundaries[1] if self.boundaries else t_c * 0.7
            self._anchors = _place_interface(tau, R, V, self.n_anchors, t_12, t_23, t_end)
        elif strat == "active_learning":
            self._anchors = _place_active(tau, R, V, self.n_anchors, self)
        else:
            self._anchors = _place_uniform(tau, R, V, self.n_anchors)
        self._anchors_computed = True

    def anchor_loss(self) -> torch.Tensor:
        """Differentiable loss at anchor points using the stitched forward."""
        if self._anchors is None or self.n_anchors <= 0:
            return torch.tensor(0.0, dtype=torch.float64)
        tau_a, R_a, V_a = self._anchors
        tau_t = torch.tensor(tau_a, dtype=torch.float64).reshape(-1, 1)
        R_ref = torch.tensor(R_a, dtype=torch.float64).reshape(-1, 1)
        V_ref = torch.tensor(V_a, dtype=torch.float64).reshape(-1, 1)
        y, w = self.xpinn.forward(tau_t)
        r_pred = torch.exp(y)
        u_pred = r_pred * w
        return torch.mean((r_pred - R_ref) ** 2 + (u_pred - V_ref) ** 2)

    def train(self, ref_data: dict | None = None):
        self.place_anchors(ref_data) if ref_data else None
        super().train(ref_data)

        # Post-training: optimize anchor loss to bias model toward reference
        if self._anchors is not None and self.n_anchors > 0 and self.lambda_anchor > 0:
            opt = torch.optim.AdamW(self.xpinn.parameters(), lr=1e-3)
            for _ in range(100):
                opt.zero_grad()
                loss = self.lambda_anchor * self.anchor_loss()
                loss.backward()
                opt.step()

    def save_checkpoint(self, path: str):
        state = {
            "xpinn": self.xpinn.state_dict(),
            "boundaries": self._boundaries,
            "reference_calibration": self._reference_calibration,
            "anchors": self._anchors,
            "n_anchors": self.n_anchors,
            "anchor_placement": self.anchor_placement,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)

    def load_checkpoint(self, path: str):
        data = torch.load(path, weights_only=False)
        self.xpinn.load_state_dict(data["xpinn"])
        self._boundaries = data.get("boundaries", None)
        self._reference_calibration = data.get("reference_calibration", None)
        self._anchors = data.get("anchors", None)
        if self._boundaries is not None:
            self.xpinn.set_boundaries(*self._boundaries)

    @property
    def anchors(self):
        return self._anchors
