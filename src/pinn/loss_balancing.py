"""Loss balancing strategies for multi-component PINN training.

Provides a common base class ``LossBalancer`` and five strategies:
  FixedWeights          — user-specified constant weights
  GradientNormBalancer  — inverse gradient-norm balancing (EMA)
  Uncertainty           — learnable log-sigma (Kendall et al.)
  SoftAdaptBalancer     — loss-rate-based adaptive weights
  AugmentedLagrangian   — multiplier-based penalty adaptation

A ``GradientRatioMonitor`` tracks gradient-norm ratios and emits
warnings when any pair exceeds a threshold for a sustained window
(default: 100x over 1000 steps).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import torch

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Logging schema keys (align with DiagnosticLogger)
# ------------------------------------------------------------------
LOGGER_LOSS_KEYS = frozenset({
    "total",
    "kinematic_residual",
    "dynamic_residual",
    "ic",
    "interface",
    "anchor",
    "weights",
})


# ------------------------------------------------------------------
# Base class
# ------------------------------------------------------------------

class LossBalancer(ABC, torch.nn.Module):
    """Abstract base for all loss-balancing strategies."""

    @abstractmethod
    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Return a weight (float) for each loss component."""
        ...

    @abstractmethod
    def get_weights(self) -> dict[str, float]:
        """Return current weights (for logging / diagnostics)."""
        ...

    def loss_names(self) -> list[str]:
        raise NotImplementedError


# ------------------------------------------------------------------
# FixedWeights
# ------------------------------------------------------------------

class FixedWeights(LossBalancer):
    def __init__(self, weights: dict[str, float]):
        super().__init__()
        self._weights = dict(weights)

    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float] | None = None,
    ) -> dict[str, float]:
        return dict(self._weights)

    def get_weights(self) -> dict[str, float]:
        return dict(self._weights)


# ------------------------------------------------------------------
# GradientNormBalancer
# ------------------------------------------------------------------

class GradientNormBalancer(LossBalancer):
    def __init__(
        self,
        loss_names: list[str],
        alpha: float = 0.3,
        momentum: float = 0.9,
        init_weight: float = 1.0,
    ):
        super().__init__()
        self._names = list(loss_names)
        self.alpha = alpha
        self.momentum = momentum
        self.register_buffer("_weights", torch.full((len(loss_names),), init_weight))
        self.register_buffer("_ema_norms", torch.zeros(len(loss_names)))

    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float],
    ) -> dict[str, float]:
        norms = torch.tensor(
            [grad_norms.get(k, 1.0) for k in self._names], dtype=torch.float64,
        ).clamp(min=1e-12)
        self._ema_norms = self.momentum * self._ema_norms + (1 - self.momentum) * norms
        mean_norm = self._ema_norms.mean()
        target = mean_norm / self._ema_norms.clamp(min=1e-12)
        self._weights = (1 - self.alpha) * self._weights + self.alpha * target
        return {k: float(self._weights[i]) for i, k in enumerate(self._names)}

    def get_weights(self) -> dict[str, float]:
        return {k: float(self._weights[i]) for i, k in enumerate(self._names)}


# Backward-compat alias
GradNorm = GradientNormBalancer


# ------------------------------------------------------------------
# Uncertainty
# ------------------------------------------------------------------

class Uncertainty(LossBalancer):
    def __init__(self, loss_names: list[str], init_log_sigma: float = 0.0):
        super().__init__()
        self._names = list(loss_names)
        self.log_sigma = torch.nn.Parameter(
            torch.full((len(loss_names),), init_log_sigma, dtype=torch.float64)
        )

    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float] | None = None,
    ) -> dict[str, float]:
        w = torch.exp(-2.0 * self.log_sigma)
        return {k: float(w[i].detach()) for i, k in enumerate(self._names)}

    def get_weights(self) -> dict[str, float]:
        with torch.no_grad():
            w = torch.exp(-2.0 * self.log_sigma)
        return {k: float(w[i]) for i, k in enumerate(self._names)}

    def weighted_loss(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        total = torch.tensor(0.0, dtype=torch.float64)
        for i, name in enumerate(self._names):
            loss = losses.get(name, torch.tensor(0.0, dtype=torch.float64))
            precision = torch.exp(-2.0 * self.log_sigma[i])
            total = total + precision * loss + self.log_sigma[i]
        return total


# ------------------------------------------------------------------
# SoftAdaptBalancer
# ------------------------------------------------------------------

class SoftAdaptBalancer(LossBalancer):
    def __init__(
        self,
        loss_names: list[str],
        beta: float = 0.9,
        init_weight: float = 1.0,
    ):
        super().__init__()
        self._names = list(loss_names)
        self.beta = beta
        self.register_buffer("_weights", torch.full((len(loss_names),), init_weight))
        self._prev_losses: dict[str, float] = {}

    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float] | None = None,
    ) -> dict[str, float]:
        current = {k: float(v.detach()) for k, v in losses.items() if k in self._names}
        if not self._prev_losses:
            self._prev_losses = current
            return {k: float(self._weights[i]) for i, k in enumerate(self._names)}
        changes = []
        for i, name in enumerate(self._names):
            prev = max(self._prev_losses.get(name, 1.0), 1e-12)
            cur = max(current.get(name, prev), 1e-12)
            changes.append(cur / prev)
        changes_t = torch.tensor(changes, dtype=torch.float64)
        total = changes_t.sum().clamp(min=1e-12)
        self._weights = self.beta * self._weights + (1 - self.beta) * (changes_t / total)
        self._prev_losses = current
        return {k: float(self._weights[i]) for i, k in enumerate(self._names)}

    def get_weights(self) -> dict[str, float]:
        return {k: float(self._weights[i]) for i, k in enumerate(self._names)}


# Backward-compat alias
SoftAdapt = SoftAdaptBalancer


# ------------------------------------------------------------------
# AugmentedLagrangian
# ------------------------------------------------------------------

class AugmentedLagrangian(LossBalancer):
    """Multiplier-based penalty adaptation.

    Weights (= multipliers) are increased when the corresponding loss
    is non-zero, driving the residual toward zero over time.
    """

    def __init__(
        self,
        loss_names: list[str],
        init_mu: float = 0.1,
        rho: float = 0.01,
        max_mu: float = 1e6,
    ):
        super().__init__()
        self._names = list(loss_names)
        self.rho = rho
        self.max_mu = max_mu
        self.register_buffer("_mu", torch.full((len(loss_names),), init_mu))

    def compute_weights(
        self,
        losses: dict[str, torch.Tensor],
        grad_norms: dict[str, float] | None = None,
    ) -> dict[str, float]:
        for i, name in enumerate(self._names):
            loss_val = float(losses.get(name, torch.tensor(0.0, dtype=torch.float64)))
            self._mu[i] = torch.tensor(
                min(float(self._mu[i]) + self.rho * abs(loss_val), self.max_mu),
                dtype=torch.float64,
            )
        return {k: float(self._mu[i]) for i, k in enumerate(self._names)}

    def get_weights(self) -> dict[str, float]:
        return {k: float(self._mu[i]) for i, k in enumerate(self._names)}


# ------------------------------------------------------------------
# GradientRatioMonitor
# ------------------------------------------------------------------

class GradientRatioMonitor:
    """Warn when any pair of gradient norms exceeds *ratio_threshold* for
    more than *window* consecutive steps."""

    def __init__(
        self,
        loss_names: list[str],
        ratio_threshold: float = 100.0,
        window: int = 1000,
    ):
        self._names = list(loss_names)
        self.ratio_threshold = ratio_threshold
        self.window = window
        self._counter = 0

    def step(self, grad_norms: dict[str, float]) -> None:
        """Record one step; may emit a warning."""
        values = [max(grad_norms.get(k, 1e-12), 1e-12) for k in self._names]
        violation = False
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                ratio = max(values[i], values[j]) / min(values[i], values[j])
                if ratio > self.ratio_threshold:
                    violation = True
                    break
            if violation:
                break

        if violation:
            self._counter += 1
            if self._counter >= self.window:
                logger.warning(
                    "GradientRatioMonitor: at least one gradient-norm ratio "
                    "exceeded %.0f for %d consecutive steps.",
                    self.ratio_threshold, self.window,
                )
                self._counter = 0
        else:
            self._counter = 0

    def reset(self) -> None:
        self._counter = 0
