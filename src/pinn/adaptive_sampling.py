"""Adaptive collocation sampling with distribution control and density floor."""

from __future__ import annotations

import numpy as np
import torch

from src.pinn.log_radius_pinn import compute_G


class AdaptiveSampler:
    def __init__(
        self,
        domain: tuple[float, float],
        n_initial: int = 200,
        a: float = 1.0,
        b: float = 1.0,
        c: float = 0.5,
        max_density_ratio: float = 0.3,
        min_domain_fraction: float = 0.05,
        density_floor: float = 0.1,
    ):
        self.domain = domain
        self.n_initial = n_initial
        self.a = a
        self.b = b
        self.c = c
        self.max_density_ratio = max_density_ratio
        self.min_domain_fraction = min_domain_fraction
        self.density_floor = density_floor
        self.points: np.ndarray | None = None

    def initial_sample(self, n_points: int | None = None, domain: tuple[float, float] | None = None) -> np.ndarray:
        """Return a uniform grid.  Override kwargs take precedence over __init__ values."""
        n = self.n_initial if n_points is None else n_points
        dom = self.domain if domain is None else domain
        self.points = np.linspace(dom[0], dom[1], n)
        return self.points.copy()

    def _compute_score(
        self,
        model: torch.nn.Module,
        tau: np.ndarray,
        ndparams: dict | None = None,
        candidate_grid_size: int = 500,
    ) -> tuple[np.ndarray, np.ndarray]:
        tau_t = torch.tensor(tau, dtype=torch.float64).reshape(-1, 1)
        tau_t.requires_grad_(True)
        y, w = model.forward(tau_t)

        dy = torch.autograd.grad(y, tau_t, torch.ones_like(y), create_graph=True, retain_graph=True)[0]
        dw = torch.autograd.grad(w, tau_t, torch.ones_like(w), create_graph=True, retain_graph=True)[0]
        r_ddot = torch.autograd.grad(dy, tau_t, torch.ones_like(dy), create_graph=True, retain_graph=True)[0]

        f1 = (dy - w).detach().cpu().numpy().flatten()
        if ndparams is not None:
            G = compute_G(y, w, tau_t, ndparams)
            f2 = (dw - G).detach().cpu().numpy().flatten()
        else:
            f2 = dw.detach().cpu().numpy().flatten()
        rdd = r_ddot.detach().cpu().numpy().flatten()

        score = self.a * np.abs(f1) + self.b * np.abs(f2) + self.c * np.abs(rdd)
        return score, tau_t.detach().cpu().numpy().flatten()

    def _compute_density_histogram(self, points: np.ndarray, bins: int = 20) -> tuple[np.ndarray, np.ndarray]:
        hist, bin_edges = np.histogram(points, bins=bins, range=self.domain, density=True)
        return hist, bin_edges

    def _enforce_distribution_control(self, new_points: np.ndarray, existing: np.ndarray) -> np.ndarray:
        combined = np.concatenate([existing, new_points])
        n_total = len(combined)
        domain_width = self.domain[1] - self.domain[0]
        half_window = self.min_domain_fraction * domain_width / 2

        # Check each small window for density violation
        kept_indices = np.arange(len(combined))
        for pt in combined:
            window_low = pt - half_window
            window_high = pt + half_window
            in_window = (combined >= window_low) & (combined <= window_high)
            n_in_window = np.sum(in_window)
            if n_in_window > self.max_density_ratio * n_total:
                # Remove some points from this window
                window_indices = np.where(in_window)[0]
                to_remove = n_in_window - int(self.max_density_ratio * n_total)
                # Randomly remove from this window (but mark as -1 instead of actually removing)
                remove_idx = np.random.choice(window_indices, size=to_remove, replace=False)
                kept_indices = np.setdiff1d(kept_indices, remove_idx)

        controlled = combined[kept_indices]
        # Enforce density floor: ensure at least density_floor fraction in smooth regions
        n_smooth = int(self.density_floor * n_total)
        if len(controlled) > 0:
            smooth = np.linspace(self.domain[0], self.domain[1], n_smooth)
            # Replace some low-density regions with ceiling points
            final = np.sort(np.unique(np.concatenate([controlled, smooth])))
        else:
            final = np.sort(np.unique(smooth))
        return final

    def refine(
        self,
        model: torch.nn.Module,
        n_add: int = 50,
        candidate_grid_size: int = 500,
        ndparams: dict | None = None,
    ) -> dict:
        if self.points is None:
            raise RuntimeError("Must call initial_sample() before refine()")

        density_before = self._compute_density_histogram(self.points)

        tau_candidates = np.linspace(self.domain[0], self.domain[1], candidate_grid_size)
        score, _ = self._compute_score(model, tau_candidates, ndparams=ndparams)

        # Mask out candidate points already present to avoid wasting budget
        if self.points is not None and len(self.points) > 0:
            for i, pt in enumerate(tau_candidates):
                if np.any(np.abs(self.points - pt) < 1e-12):
                    score[i] = -np.inf

        # Greedy top-k selection for stronger concentration in high-residual regions
        n_select = min(n_add, len(tau_candidates))
        new_indices = np.argpartition(-score, n_select - 1)[:n_select]
        new_points = tau_candidates[new_indices]

        self.points = self._enforce_distribution_control(new_points, self.points)

        density_after = self._compute_density_histogram(self.points)

        return {
            "collocation_count": len(self.points),
            "collapse_window_density": float(np.mean(density_after[0])),
            "added_points": len(new_points),
            "residual_distribution_before": density_before[0].tolist(),
            "residual_distribution_after": density_after[0].tolist(),
        }
