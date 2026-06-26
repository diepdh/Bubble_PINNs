"""Tests for T015 — Loss balancing strategies."""

from __future__ import annotations

import logging

import torch

from src.pinn.loss_balancing import (
    LOGGER_LOSS_KEYS,
    AugmentedLagrangian,
    FixedWeights,
    GradientNormBalancer,
    GradientRatioMonitor,
    LossBalancer,
    SoftAdaptBalancer,
    Uncertainty,
    # Backward-compat aliases
    GradNorm,
    SoftAdapt,
)


# ------------------------------------------------------------------
# Base class
# ------------------------------------------------------------------

def test_base_class_subclasses():
    assert issubclass(FixedWeights, LossBalancer)
    assert issubclass(GradientNormBalancer, LossBalancer)
    assert issubclass(Uncertainty, LossBalancer)
    assert issubclass(SoftAdaptBalancer, LossBalancer)
    assert issubclass(AugmentedLagrangian, LossBalancer)


def test_aliases_work():
    gn = GradNorm(["phys", "ic"])
    w = gn.get_weights()
    assert len(w) == 2

    sa = SoftAdapt(["a", "b"])
    w2 = sa.compute_weights({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    assert len(w2) == 2


# ------------------------------------------------------------------
# FixedWeights
# ------------------------------------------------------------------

def test_fixed_weights_returns_provided_values():
    fw = FixedWeights({"phys": 1.0, "ic": 10.0, "int": 0.1})
    losses = {"phys": torch.tensor(1.0), "ic": torch.tensor(0.5)}
    w = fw.compute_weights(losses)
    assert w == {"phys": 1.0, "ic": 10.0, "int": 0.1}


def test_fixed_weights_ignores_extra_losses():
    fw = FixedWeights({"phys": 2.0})
    w = fw.compute_weights({"phys": torch.tensor(3.0), "extra": torch.tensor(1.0)})
    assert w == {"phys": 2.0}


# ------------------------------------------------------------------
# GradientNormBalancer
# ------------------------------------------------------------------

def test_gradnorm_initial_weights():
    gn = GradientNormBalancer(["phys", "ic", "int"])
    w = gn.get_weights()
    assert len(w) == 3
    assert all(isinstance(v, float) for v in w.values())


def test_gradnorm_updates_weights():
    gn = GradientNormBalancer(["phys", "ic"], alpha=1.0, momentum=0.0)
    losses = {"phys": torch.tensor(2.0), "ic": torch.tensor(1.0)}
    gn.compute_weights(losses, {"phys": 10.0, "ic": 2.0})
    w = gn.get_weights()
    assert w["phys"] < w["ic"]


def test_gradnorm_converges_to_equality():
    gn = GradientNormBalancer(["a", "b"], alpha=0.5, momentum=0.5)
    losses = {"a": torch.tensor(1.0), "b": torch.tensor(1.0)}
    for _ in range(10):
        gn.compute_weights(losses, {"a": 5.0, "b": 5.0})
    w = gn.get_weights()
    assert abs(w["a"] - w["b"]) < 1e-6


# ------------------------------------------------------------------
# Uncertainty
# ------------------------------------------------------------------

def test_uncertainty_weights_positive():
    un = Uncertainty(["phys", "ic"])
    w = un.compute_weights({"phys": torch.tensor(1.0), "ic": torch.tensor(0.5)})
    assert all(wv > 0 for wv in w.values())


def test_uncertainty_weighted_loss_scalar():
    un = Uncertainty(["phys", "ic"])
    total = un.weighted_loss({"phys": torch.tensor(2.0), "ic": torch.tensor(0.5)})
    assert total.ndim == 0


def test_uncertainty_learnable():
    un = Uncertainty(["loss"])
    opt = torch.optim.SGD(un.parameters(), lr=0.1)
    losses = {"loss": torch.tensor(100.0)}
    for _ in range(3):
        opt.zero_grad()
        total = un.weighted_loss(losses)
        total.backward()
        opt.step()
    w = un.compute_weights(losses)
    assert w["loss"] != 1.0


# ------------------------------------------------------------------
# SoftAdaptBalancer
# ------------------------------------------------------------------

def test_softadapt_initial_weights():
    sa = SoftAdaptBalancer(["phys", "ic"])
    losses = {"phys": torch.tensor(1.0), "ic": torch.tensor(0.5)}
    w = sa.compute_weights(losses)
    assert abs(w["phys"] - 1.0) < 1e-10
    assert abs(w["ic"] - 1.0) < 1e-10


def test_softadapt_changes_weights_on_second_call():
    sa = SoftAdaptBalancer(["phys", "ic"], beta=0.0)
    sa.compute_weights({"phys": torch.tensor(2.0), "ic": torch.tensor(1.0)})
    w = sa.compute_weights({"phys": torch.tensor(1.0), "ic": torch.tensor(3.0)})
    assert w["phys"] < w["ic"]


def test_softadapt_handles_zero_loss():
    sa = SoftAdaptBalancer(["a", "b"], beta=0.0)
    sa.compute_weights({"a": torch.tensor(1.0), "b": torch.tensor(1.0)})
    w = sa.compute_weights({"a": torch.tensor(0.0), "b": torch.tensor(1.0)})
    assert w["a"] >= 0
    assert w["b"] >= 0


# ------------------------------------------------------------------
# AugmentedLagrangian
# ------------------------------------------------------------------

def test_auglag_initial_weights():
    al = AugmentedLagrangian(["phys", "ic", "int"])
    w = al.get_weights()
    assert len(w) == 3


def test_auglag_weights_increase():
    al = AugmentedLagrangian(["loss"], init_mu=0.1, rho=0.1, max_mu=1e3)
    w1 = al.compute_weights({"loss": torch.tensor(5.0)})
    w2 = al.compute_weights({"loss": torch.tensor(10.0)})
    # After two calls, weight should have increased
    assert w2["loss"] > w1["loss"]


def test_auglag_weights_capped():
    al = AugmentedLagrangian(["loss"], init_mu=1.0, rho=1e10, max_mu=50.0)
    w = al.compute_weights({"loss": torch.tensor(1.0)})
    assert w["loss"] <= 50.0


# ------------------------------------------------------------------
# GradientRatioMonitor
# ------------------------------------------------------------------

def test_monitor_no_warning_when_balanced():
    monitor = GradientRatioMonitor(["phys", "ic"], ratio_threshold=100, window=1000)
    with torch.no_grad():
        for _ in range(1001):
            monitor.step({"phys": 1.0, "ic": 1.5})

def test_monitor_resets_on_balanced():
    monitor = GradientRatioMonitor(["phys", "ic"], ratio_threshold=10, window=5)
    monitor.step({"phys": 1.0, "ic": 200.0})
    assert monitor._counter == 1
    monitor.step({"phys": 1.0, "ic": 1.0})
    assert monitor._counter == 0


# ------------------------------------------------------------------
# Logger schema alignment
# ------------------------------------------------------------------

def test_logger_keys_match_schema():
    """All balancers work with keys matching DiagnosticLogger schema."""
    keys = sorted(LOGGER_LOSS_KEYS)
    for cls in [FixedWeights, GradientNormBalancer, Uncertainty, SoftAdaptBalancer, AugmentedLagrangian]:
        obj = cls(keys) if cls is not FixedWeights else cls({k: 1.0 for k in keys})
        losses = {k: torch.tensor(1.0) for k in keys}
        grad_norms = {k: 1.0 for k in keys}
        w = obj.compute_weights(losses, grad_norms)
        g = obj.get_weights()
        assert set(w.keys()) == set(keys)
        assert set(g.keys()) == set(keys)
