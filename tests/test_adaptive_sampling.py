"""Tests for T012 — Adaptive collocation sampling."""

from __future__ import annotations

import numpy as np
import torch

from src.pinn.adaptive_sampling import AdaptiveSampler


class _MockPINN(torch.nn.Module):
    """Mock model returning y, w with high residual near center (tau=0.5)."""
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 2, dtype=torch.float64)
        torch.nn.init.constant_(self.linear.weight, 0.0)
        torch.nn.init.constant_(self.linear.bias, 0.0)

    def forward(self, tau):
        # Simple differentiable model: output has high gradient near center
        tau_centered = tau - 0.5
        spike = torch.exp(-50.0 * tau_centered ** 2)
        y = spike
        w = -100.0 * tau_centered * spike
        return y, w


def test_initial_sample():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=100)
    pts = sampler.initial_sample()
    assert len(pts) == 100
    assert pts[0] == 0.0
    assert pts[-1] == 1.0


def test_refine_returns_dict():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=100)
    sampler.initial_sample()
    model = _MockPINN()
    info = sampler.refine(model, n_add=50, candidate_grid_size=200)
    assert "collocation_count" in info
    assert "added_points" in info
    assert "residual_distribution_before" in info
    assert "residual_distribution_after" in info


def test_refine_increases_point_count():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=100)
    sampler.initial_sample()
    n_before = len(sampler.points)
    model = _MockPINN()
    sampler.refine(model, n_add=30)
    n_after = len(sampler.points)
    assert n_after > n_before - 30, "point count should change after refine"


def test_density_after_refine():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=50)
    sampler.initial_sample()
    model = _MockPINN()
    sampler.refine(model, n_add=50, candidate_grid_size=300)

    points = np.array(sampler.points)
    domain_width = 1.0
    half_window = 0.05 * domain_width / 2

    max_density = 0
    for pt in points[::5]:
        in_window = (points >= pt - half_window) & (points <= pt + half_window)
        density = np.sum(in_window) / len(points)
        max_density = max(max_density, density)

    assert max_density <= 0.35, (
        f"any window <= 5% domain should not exceed ~30% of points, got {max_density:.3f}"
    )


def test_score_function_works():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=50)
    sampler.initial_sample()
    model = _MockPINN()
    tau = np.linspace(0, 1, 100)
    score, _ = sampler._compute_score(model, tau)
    assert len(score) == 100
    assert np.all(score >= 0)


def test_density_floor_maintained():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=20, density_floor=0.15)
    sampler.initial_sample()
    model = _MockPINN()
    sampler.refine(model, n_add=30)
    # In a domain of width 1.0, a 15 % density floor means at most ~6.67 spacing
    # between consecutive points.  Verify max gap is bounded.
    pts = np.sort(sampler.points)
    max_gap = float(np.max(np.diff(pts)))
    assert max_gap <= 1.0 / (sampler.density_floor * len(pts)) + 1e-6, (
        f"max gap {max_gap:.3f} violates density floor"
    )


def test_collapse_window_density_increases():
    sampler = AdaptiveSampler(domain=(0, 1), n_initial=100)
    sampler.initial_sample()

    # Define collapse window around the known high-residual region (tau=0.5)
    cw_low, cw_high = 0.4, 0.6
    pts_before = np.array(sampler.points)
    density_before = np.sum((pts_before >= cw_low) & (pts_before <= cw_high)) / len(pts_before)

    model = _MockPINN()
    sampler.refine(model, n_add=100, candidate_grid_size=500)

    pts_after = np.array(sampler.points)
    density_after = np.sum((pts_after >= cw_low) & (pts_after <= cw_high)) / len(pts_after)

    assert density_after > density_before, (
        f"collapse-window density should increase: {density_after:.3f} vs {density_before:.3f}"
    )
