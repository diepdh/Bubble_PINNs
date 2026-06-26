"""Causal/progressive trainer with temporal window growth and gate validation.

Training proceeds through windows [0, T_1], [0, T_2], ..., [0, T_end].
After each window, gate metrics are checked on an independent validation grid.
If a window fails, retries (max 3) with adjusted hyper-parameters are attempted;
otherwise the run is marked FAILED_GATE.

Public API:
  CausalTrainer(...)
    .grow_window(T_start, T_steps, gate_config=None)  -> (status, metrics_dict)
    .train()                                            -> 'PASS' | 'FAILED_GATE'
    .get_history()                                      -> dict
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from src.pinn.log_radius_pinn import compute_G


_F1_CHAR = 1.0
_F2_CHAR = 10.0


def _compute_gate_residuals(
    model: torch.nn.Module,
    tau: torch.Tensor,
    ndparams: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-point f1 and f2 residuals on *tau*."""
    tau = tau.detach().requires_grad_(True)
    y, w = model(tau)
    dy = torch.autograd.grad(y, tau, torch.ones_like(y), create_graph=True, retain_graph=True)[0]
    dw = torch.autograd.grad(w, tau, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
    f1 = (dy - w) / _F1_CHAR
    G = compute_G(y, w, tau, ndparams)
    f2 = (dw - G) / _F2_CHAR
    return f1.detach(), f2.detach()


def _event_metrics_from_pred(
    tau_eval: np.ndarray,
    r_pred: np.ndarray,
    v_pred: np.ndarray,
    ref_t_c: float | None = None,
    ref_R_min: float | None = None,
) -> dict:
    """Compute t_c and R_min errors from predicted and reference."""
    imin = int(np.argmin(r_pred))
    pred_R_min = float(r_pred[imin])
    pred_t_c = float(tau_eval[imin])

    # Find zero crossing of V (more accurate t_c)
    signs = np.sign(v_pred)
    for i in range(1, len(signs)):
        if signs[i - 1] < 0 and signs[i] >= 0:
            pred_t_c = float(tau_eval[i])
            break

    out: dict = {"predicted_t_c": pred_t_c, "predicted_R_min": pred_R_min}
    if ref_t_c is not None and ref_t_c > 0:
        out["t_c_error_rel"] = float(abs(pred_t_c - ref_t_c) / ref_t_c)
    if ref_R_min is not None and ref_R_min > 0:
        out["R_min_error_rel"] = float(abs(pred_R_min - ref_R_min) / ref_R_min)
    return out


def _endpoint_tail_rms(f: np.ndarray, tail_fraction: float = 0.1) -> tuple[float, float]:
    """RMS of full array vs last *tail_fraction* portion."""
    n = len(f)
    n_tail = max(1, int(n * tail_fraction))
    full_rms = float(np.sqrt(np.mean(f ** 2)))
    tail_rms = float(np.sqrt(np.mean(f[-n_tail:] ** 2)))
    return full_rms, tail_rms


def _check_gate(
    f1: torch.Tensor,
    f2: torch.Tensor,
    r_pred: torch.Tensor | None = None,
    rms_threshold: float = 1e-4,
    p95_threshold: float = 1e-3,
    max_threshold: float = 1e-2,
    interface_r_threshold: float = 1e-5,
    interface_v_threshold: float = 1e-4,
    event_metrics: dict | None = None,
    t_c_threshold: float = 0.005,
    R_min_threshold: float = 0.01,
) -> tuple[bool, dict]:
    """Check all gate criteria.  Returns (passed, info_dict)."""
    f = torch.sqrt(f1 ** 2 + f2 ** 2)
    f_np = f.cpu().numpy().flatten()

    rms = float(np.sqrt(np.mean(f_np ** 2)))
    p95 = float(np.percentile(np.abs(f_np), 95))
    fmax = float(np.max(np.abs(f_np)))
    n_nan = int(torch.sum(torch.isnan(f1))) + int(torch.sum(torch.isnan(f2)))
    n_inf = int(torch.sum(torch.isinf(f1))) + int(torch.sum(torch.isinf(f2)))
    n_pos = 0
    if r_pred is not None:
        n_pos = int(torch.sum(r_pred <= 0).cpu().numpy())

    full_rms, tail_rms = _endpoint_tail_rms(f_np)

    passed = all([
        rms <= rms_threshold,
        p95 <= p95_threshold,
        fmax <= max_threshold,
        n_nan == 0,
        n_inf == 0,
        n_pos == 0,
        tail_rms <= 5.0 * full_rms if full_rms > 0 else True,
    ])

    if event_metrics is not None:
        t_c_err = event_metrics.get("t_c_error_rel", 0.0)
        r_min_err = event_metrics.get("R_min_error_rel", 0.0)
        passed = passed and (t_c_err <= t_c_threshold) and (r_min_err <= R_min_threshold)

    info = {
        "rms": rms,
        "p95": p95,
        "max": fmax,
        "tail_rms": tail_rms,
        "full_rms": full_rms,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "positivity_violations": n_pos,
        "passed": passed,
    }
    if event_metrics is not None:
        info.update(event_metrics)
    return passed, info


class CausalTrainer:
    """Progressive training with temporal window growth and gate validation.

    Parameters
    ----------
    model : nn.Module
        PINN model.
    loss_fn : callable(model, tau) -> (loss, info_dict)
        Physics loss function.
    ndparams : dict
        Nondimensional parameters for physics residual.
    tau_end : float
        End of temporal domain.
    n_windows : int
        Number of windows (default 5).
    max_adam_steps : int
        Max AdamW iterations per window (default 50 000).
    patience : int
        Early-stopping patience in Adam steps (default 5000).
    max_lbfgs_steps : int
        Max L-BFGS iterations per window (default 5000).
    max_retries : int
        Max retries per window before FAILED_GATE (default 3).
    lr : float
        Base learning rate.
    n_collocation : int
        Number of collocation points per window.
    n_val_points : int
        Number of validation points for gate check.
    gate_config : dict | None
        Default gate thresholds (can be overridden per call).
    ref_data : dict | None
        Reference solution for event metrics:
        {"tau": np.ndarray, "R": np.ndarray, "V": np.ndarray,
         "t_c": float, "R_min": float}
    collapse_tau : float | None
        Approximate tau of collapse (for relaxed thresholds).
    state_dir : str | None
        Directory for FAILED_GATE state persistence.
    """

    _GATE_COLLAPSE_OVERRIDES = {
        "rms_threshold": 5e-4,
        "max_threshold": 5e-2,
    }

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: Callable,
        ndparams: dict,
        tau_end: float,
        n_windows: int = 5,
        max_adam_steps: int = 50000,
        patience: int = 5000,
        max_lbfgs_steps: int = 5000,
        max_retries: int = 3,
        lr: float = 1e-3,
        n_collocation: int = 500,
        n_val_points: int = 2000,
        gate_config: dict | None = None,
        ref_data: dict | None = None,
        collapse_tau: float | None = None,
        state_dir: str | None = None,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.ndparams = ndparams
        self.tau_end = tau_end
        self.n_windows = n_windows
        self.max_adam_steps = max_adam_steps
        self.patience = patience
        self.max_lbfgs_steps = max_lbfgs_steps
        self.max_retries = max_retries
        self.lr = lr
        self.n_collocation = n_collocation
        self.n_val_points = n_val_points
        self.ref_data = ref_data
        self.collapse_tau = collapse_tau
        self.state_dir = Path(state_dir) if state_dir else None

        # Default gate config
        self.gate_config: dict = {
            "rms_threshold": 1e-4,
            "p95_threshold": 1e-3,
            "max_threshold": 1e-2,
            "interface_r_threshold": 1e-5,
            "interface_v_threshold": 1e-4,
            "t_c_threshold": 0.005,
            "R_min_threshold": 0.01,
        }
        if gate_config:
            self.gate_config.update(gate_config)

        self.window_ends = np.linspace(0.1, 1.0, n_windows) * tau_end
        self.window_ends[-1] = tau_end

        self.history: dict[str, list] = {
            "window_end": [],
            "retry": [],
            "status": [],
            "gate_rms": [],
            "gate_p95": [],
            "gate_max": [],
            "gate_tail_rms": [],
            "gate_full_rms": [],
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def grow_window(
        self,
        T_start: float,
        T_steps: float,
        gate_config: dict | None = None,
    ) -> tuple[str, dict]:
        """Grow temporal window from *T_start* by *T_steps*, train, check gate.

        Returns (status, metrics_dict).
        """
        T_new = min(T_start + T_steps, self.tau_end)
        effective_gc = dict(self.gate_config)
        if gate_config:
            effective_gc.update(gate_config)

        if self.collapse_tau is not None and T_start <= self.collapse_tau <= T_new:
            effective_gc["rms_threshold"] = self._GATE_COLLAPSE_OVERRIDES["rms_threshold"]
            effective_gc["max_threshold"] = self._GATE_COLLAPSE_OVERRIDES["max_threshold"]

        for retry in range(self.max_retries + 1):
            status, ginfo = self._attempt_window(T_new, effective_gc, retry)
            self.history["window_end"].append(T_new)
            self.history["retry"].append(retry)
            self.history["status"].append(status)
            self.history["gate_rms"].append(ginfo.get("rms", -1.0))
            self.history["gate_p95"].append(ginfo.get("p95", -1.0))
            self.history["gate_max"].append(ginfo.get("max", -1.0))
            self.history["gate_tail_rms"].append(ginfo.get("tail_rms", -1.0))
            self.history["gate_full_rms"].append(ginfo.get("full_rms", -1.0))

            if status == "PASS":
                return "PASS", ginfo
            if retry < self.max_retries:
                self._adjust_for_retry(retry)

        self._persist_failed_gate(T_new)
        return "FAILED_GATE", ginfo

    def train(self) -> str:
        """Run progressive training over all pre-defined windows.

        Delegates to grow_window() for each step.
        Returns 'PASS' or 'FAILED_GATE'.
        """
        current = 0.0
        for T in self.window_ends:
            step = T - current
            status, _ = self.grow_window(current, step)
            if status == "FAILED_GATE":
                return "FAILED_GATE"
            current = T
        return "PASS"

    def get_history(self) -> dict:
        return dict(self.history)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _attempt_window(
        self, T: float, gate_config: dict, retry: int,
    ) -> tuple[str, dict]:
        """Single attempt: train on [0, T], then check gate."""
        tau = torch.linspace(0, T, self.n_collocation, dtype=torch.float64).reshape(-1, 1)
        tau.requires_grad_(True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: min(1.0, s / 500),
        )

        best_model_state = None
        best_loss_val = float("inf")
        patience_counter = 0

        for step in range(self.max_adam_steps):
            optimizer.zero_grad()
            loss, _ = self.loss_fn(self.model, tau)
            loss.backward()
            optimizer.step()
            scheduler.step()

            l_val = float(loss.detach())
            if l_val < best_loss_val:
                best_loss_val = l_val
                best_model_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        lbfgs = torch.optim.LBFGS(
            self.model.parameters(),
            lr=1.0,
            max_iter=self.max_lbfgs_steps,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )
        lbfgs.step(lambda: self._lbfgs_closure(lbfgs, tau))

        passed, ginfo = self._gate_check(T, gate_config)
        return ("PASS", ginfo) if passed else ("FAILED_GATE", ginfo)

    def _lbfgs_closure(self, lbfgs: torch.optim.LBFGS, tau: torch.Tensor) -> torch.Tensor:
        lbfgs.zero_grad()
        loss, _ = self.loss_fn(self.model, tau)
        loss.backward()
        return loss

    def _gate_check(self, T: float, gate_config: dict) -> tuple[bool, dict]:
        """Evaluate gate on an independent validation grid."""
        val_tau = torch.linspace(0, T, self.n_val_points, dtype=torch.float64).reshape(-1, 1)
        f1, f2 = _compute_gate_residuals(self.model, val_tau, self.ndparams)
        with torch.no_grad():
            y, _ = self.model(val_tau)
            r = torch.exp(y)

        event_metrics = None
        if self.ref_data is not None:
            tau_eval = val_tau.detach().cpu().numpy().flatten()
            _, _, r_pred, v_pred = self._predict_on(tau_eval)
            event_metrics = _event_metrics_from_pred(
                tau_eval, r_pred, v_pred,
                ref_t_c=self.ref_data.get("t_c"),
                ref_R_min=self.ref_data.get("R_min"),
            )

        return _check_gate(
            f1, f2, r_pred=r,
            rms_threshold=gate_config.get("rms_threshold", 1e-4),
            p95_threshold=gate_config.get("p95_threshold", 1e-3),
            max_threshold=gate_config.get("max_threshold", 1e-2),
            interface_r_threshold=gate_config.get("interface_r_threshold", 1e-5),
            interface_v_threshold=gate_config.get("interface_v_threshold", 1e-4),
            event_metrics=event_metrics,
            t_c_threshold=gate_config.get("t_c_threshold", 0.005),
            R_min_threshold=gate_config.get("R_min_threshold", 0.01),
        )

    def _predict_on(self, tau_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate model on 1-D array, return y, w, r, v as numpy."""
        tau_t = torch.tensor(tau_np, dtype=torch.float64).reshape(-1, 1)
        with torch.no_grad():
            y, w = self.model(tau_t)
            r = torch.exp(y)
            v = r * w
        return (
            y.numpy().flatten(),
            w.numpy().flatten(),
            r.numpy().flatten(),
            v.numpy().flatten(),
        )

    def _adjust_for_retry(self, retry: int) -> None:
        """Modify hyper-parameters for the next retry."""
        if retry == 0:
            self.lr *= 2.0
        elif retry == 1:
            self.n_collocation = int(self.n_collocation * 1.5)
        elif retry == 2:
            self.lr *= 0.5
            self._reinit_model()

    def _reinit_model(self) -> None:
        """Re-initialize model weights."""
        for layer in self.model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()

    def _persist_failed_gate(self, T: float) -> None:
        """Write FAILED_GATE state to disk."""
        if self.state_dir is None:
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "status": "FAILED_GATE",
            "failed_at_T": T,
            "history": self.history,
        }
        path = self.state_dir / "failed_gate.json"
        with open(path, "w") as f:
            json.dump(record, f, indent=2, default=str)
