"""Compare adaptive vs uniform collocation sampling on a sharp feature.

Exact solution: u(x) = sin(2*pi*x) + 0.5*exp(-200*(x-0.5)^2)

Runs adaptive first to determine the final point count, then runs uniform
with the **identical** count so that the comparison is budget-fair.

Artifacts written to results/ablation/A4/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import REPO_ROOT
from src.pinn.adaptive_sampling import AdaptiveSampler
from src.seed_control import set_seed


def relative_L2(pred: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sqrt(np.sum((pred - ref) ** 2)))
    den = float(np.sqrt(np.sum(ref ** 2)))
    return num / den if den > 0 else num


class OraclePINN(torch.nn.Module):
    """Pre-trained on exact u, du/dx; used for adaptive scoring."""
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, 32, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 2, dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[..., 0:1], out[..., 1:2]


class StudentPINN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, 32, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 32, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 1, dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def exact_u(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * x) + 0.5 * np.exp(-200.0 * (x - 0.5) ** 2)


def exact_dudx(x: np.ndarray) -> np.ndarray:
    return 2 * np.pi * np.cos(2 * np.pi * x) + 0.5 * (-400.0 * (x - 0.5)) * np.exp(-200.0 * (x - 0.5) ** 2)


def main():
    set_seed(42)
    domain = (0.0, 1.0)
    n_steps = 3000
    lr = 1e-3
    cw_low, cw_high = 0.45, 0.55

    # Exact on dense grid
    x_dense = np.linspace(0, 1, 2000)
    u_dense = exact_u(x_dense)
    dudx_dense = exact_dudx(x_dense)

    # Train oracle
    oracle = OraclePINN()
    opt_o = torch.optim.AdamW(oracle.parameters(), lr=lr)
    x_oracle = torch.tensor(x_dense, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    u_target = torch.tensor(u_dense, dtype=torch.float64).reshape(-1, 1)
    w_target = torch.tensor(dudx_dense, dtype=torch.float64).reshape(-1, 1)
    for _ in range(3000):
        opt_o.zero_grad()
        uo, wo = oracle(x_oracle)
        loss_o = torch.mean((uo - u_target) ** 2 + (wo - w_target) ** 2)
        loss_o.backward()
        opt_o.step()

    # ===================== ADAPTIVE (run first to get final count) =====================
    set_seed(42)
    model_a = StudentPINN()
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=lr)
    sampler = AdaptiveSampler(
        domain=domain,
        n_initial=15,
        a=0.1,
        b=0.1,
        c=10.0,
        max_density_ratio=1.0,
        min_domain_fraction=1.0,
        density_floor=0.0,
    )
    x_np_a = sampler.initial_sample()

    for step in range(n_steps):
        idx_a = np.clip(np.round(x_np_a * 1999).astype(int), 0, 1999)
        x_a = torch.tensor(x_np_a, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
        u_a = torch.tensor(u_dense[idx_a], dtype=torch.float64).reshape(-1, 1)
        opt_a.zero_grad()
        up = model_a(x_a)
        loss = torch.mean((up - u_a) ** 2)
        loss.backward()
        opt_a.step()

        if step > 0 and step % 1000 == 0:
            sampler.refine(oracle, n_add=15)
            x_np_a = sampler.points

    n_final = len(sampler.points)
    # Ensure uniqueness to avoid count mismatch with uniform
    sampler.points = np.unique(sampler.points)
    n_final = len(sampler.points)

    with torch.no_grad():
        x_eval = torch.linspace(0, 1, 2000, dtype=torch.float64).reshape(-1, 1)
        up_a = model_a(x_eval)
    u_a_np = up_a.numpy().flatten()
    global_a = relative_L2(u_a_np, u_dense)
    cw_mask = (x_dense >= cw_low) & (x_dense <= cw_high)
    collapse_a = relative_L2(u_a_np[cw_mask], u_dense[cw_mask])

    # ===================== UNIFORM (same count as adaptive) =====================
    set_seed(42)
    model_u = StudentPINN()
    opt_u = torch.optim.AdamW(model_u.parameters(), lr=lr)
    x_u = torch.linspace(0, 1, n_final, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    idx_u = np.clip(np.round(x_u.detach().numpy().flatten() * 1999).astype(int), 0, 1999)
    u_u = torch.tensor(u_dense[idx_u], dtype=torch.float64).reshape(-1, 1)

    for _ in range(n_steps):
        opt_u.zero_grad()
        up = model_u(x_u)
        loss = torch.mean((up - u_u) ** 2)
        loss.backward()
        opt_u.step()

    with torch.no_grad():
        x_eval = torch.linspace(0, 1, 2000, dtype=torch.float64).reshape(-1, 1)
        up_u = model_u(x_eval)
    u_u_np = up_u.numpy().flatten()
    global_u = relative_L2(u_u_np, u_dense)
    collapse_u = relative_L2(u_u_np[cw_mask], u_dense[cw_mask])

    # ---- Artifacts ----
    a4 = Path(REPO_ROOT) / "results" / "ablation" / "A4"
    a4.mkdir(parents=True, exist_ok=True)

    metrics = {
        "uniform": {"global_L2": global_u, "collapse_L2": collapse_u, "n_points": n_final},
        "adaptive": {"global_L2": global_a, "collapse_L2": collapse_a, "n_points": n_final},
        "improvement_collapse_L2_pct": float((collapse_u - collapse_a) / collapse_u * 100) if collapse_u > 0 else 0.0,
        "note": "Synthetic benchmark: u(x)=sin(2*pi*x)+0.5*exp(-200*(x-0.5)^2)",
    }
    with open(a4 / "adaptive_vs_uniform.json", "w") as f:
        json.dump(metrics, f, indent=2)

    summary = (
        "# Adaptive vs Uniform Collocation Sampling (T012)\n\n"
        "## Setup\n"
        "- Synthetic exact solution: u(x) = sin(2*pi*x) + 0.5*exp(-200*(x-0.5)^2)\n"
        f"- Domain: [{domain[0]}, {domain[1]}]\n"
        f"- Both methods use exactly {n_final} collocation points (budget-fair)\n"
        f"- Training steps: {n_steps} AdamW @ lr={lr}\n"
        f"- Collapse window: x in [{cw_low}, {cw_high}]\n"
        "- Loss: supervised MSE against exact u\n"
        "- Adaptive uses oracle PINN (pre-trained on exact ref) for score\n\n"
        "## Results\n"
        "| Method | Global L2 | Collapse L2 |\n"
        "|--------|-----------|-------------|\n"
        f"| Uniform | {global_u:.4e} | {collapse_u:.4e} |\n"
        f"| Adaptive | {global_a:.4e} | {collapse_a:.4e} |\n\n"
        "## Improvement\n"
        f"- Collapse-window error reduction: **{metrics['improvement_collapse_L2_pct']:.1f}%**\n"
        "- Target: >= 50%\n"
        f"- Status: **{'PASS' if metrics['improvement_collapse_L2_pct'] >= 50 else 'FAIL'}**\n"
    )
    with open(a4 / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary)

    print(summary)


if __name__ == "__main__":
    main()
