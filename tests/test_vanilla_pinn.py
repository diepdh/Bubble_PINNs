"""Tests for T010 — Vanilla PINN baseline."""

from __future__ import annotations

import tempfile

import numpy as np
import torch

from src.pinn.hard_constraints import HardICWrapper
from src.pinn.vanilla import MLP, VanillaPINN, soft_ic_loss
from src.training.callbacks import CheckpointCallback, EarlyStopping
from src.training.trainer import Trainer


def test_mlp_forward():
    net = MLP(in_dim=1, out_dim=2, hidden_dim=16, num_layers=3)
    tau = torch.rand(10, 1, dtype=torch.float64)
    out = net(tau)
    assert out.shape == (10, 2)
    assert out.dtype == torch.float64


def test_vanilla_pinn_soft_ic_shape():
    model = VanillaPINN(hard_ic=False)
    tau = torch.linspace(0, 1, 20).reshape(-1, 1)
    r, u = model(tau)
    assert r.shape == (20, 1)
    assert u.shape == (20, 1)
    assert r.dtype == torch.float64


def test_vanilla_pinn_hard_ic_satisfied():
    model = VanillaPINN(hard_ic=True)
    tau = torch.zeros(1, 1, dtype=torch.float64)
    r, u = model(tau)
    r_val = float(r[0].detach())
    u_val = float(u[0].detach())
    assert abs(r_val - 1.0) < 1e-14, f"r(0) = {r_val}, expected 1.0"
    assert abs(u_val - 0.0) < 1e-14, f"u(0) = {u_val}, expected 0.0"


def test_vanilla_pinn_hard_ic_via_wrapper():
    net = MLP(in_dim=1, out_dim=2, hidden_dim=16, num_layers=3)
    wrapper = HardICWrapper(net)
    tau = torch.zeros(1, 1, dtype=torch.float64)
    r, u = wrapper(tau)
    r_val = float(r[0].detach())
    u_val = float(u[0].detach())
    assert abs(r_val - 1.0) < 1e-14
    assert abs(u_val - 0.0) < 1e-14


def test_soft_ic_loss_zero_at_ic():
    r = torch.tensor([[1.0]], dtype=torch.float64)
    u = torch.tensor([[0.0]], dtype=torch.float64)
    loss = soft_ic_loss(r, u, lambda_ic=10.0)
    assert float(loss) == 0.0


def test_soft_ic_loss_positive():
    r = torch.tensor([[2.0]], dtype=torch.float64)
    u = torch.tensor([[0.5]], dtype=torch.float64)
    loss = soft_ic_loss(r, u, lambda_ic=1.0)
    assert float(loss) > 0.0


def test_checkpoint_callback_saves():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = CheckpointCallback(save_dir=tmp, monitor="val_loss")
        ckpt({"val_loss": 0.5, "epoch": 1})
        assert ckpt.best_path is not None


def test_early_stopping_triggers():
    es = EarlyStopping(patience=3, min_delta=0.0, monitor="val_loss")
    for i in range(4):
        es({"val_loss": float(i)})
    assert es.early_stop


def test_early_stopping_not_triggers_on_improvement():
    es = EarlyStopping(patience=3, min_delta=0.0, monitor="val_loss")
    for val in [0.5, 0.4, 0.3, 0.2]:
        es({"val_loss": val})
    assert not es.early_stop


def test_trainer_init():
    model = VanillaPINN(hard_ic=False, hidden_dim=8, num_layers=2)
    with tempfile.TemporaryDirectory() as tmp:
        trainer = Trainer(model=model, loss_fn=lambda: torch.tensor(0.0), checkpoint_dir=tmp)
        assert trainer.optimizer_adam is not None
        assert trainer.model is model


def test_trainer_adam_step():
    model = VanillaPINN(hard_ic=True, hidden_dim=8, num_layers=2)
    tau = torch.linspace(0, 0.1, 10).reshape(-1, 1)
    with tempfile.TemporaryDirectory() as tmp:
        def closure():
            r, u = model(tau)
            return torch.mean(r ** 2 + u ** 2)
        trainer = Trainer(model=model, loss_fn=closure, lr=1e-2, checkpoint_dir=tmp)
        history = trainer.train_adam(closure, n_iterations=5)
        assert len(history["train_loss"]) == 5
        assert history["train_loss"][-1] < history["train_loss"][0]


def test_trainer_lbfgs_step():
    model = VanillaPINN(hard_ic=True, hidden_dim=8, num_layers=2)
    tau = torch.linspace(0, 0.1, 10).reshape(-1, 1)
    with tempfile.TemporaryDirectory() as tmp:
        def closure():
            r, u = model(tau)
            return torch.mean(r ** 2 + u ** 2)
        trainer = Trainer(model=model, loss_fn=closure, lr=1e-2, checkpoint_dir=tmp)
        trainer.train_adam(closure, n_iterations=10)
        loss_before = float(closure())
        trainer.train_lbfgs(closure)
        loss_after = float(closure())
        assert loss_after <= loss_before * 1.1 or loss_after < 1e-6


def test_baseline_pipeline_saves_artifacts():
    """Integration test: run short baseline pipeline, verify artifacts."""
    import json
    import os
    from pathlib import Path

    import numpy as np
    from src.config import REPO_ROOT

    with tempfile.TemporaryDirectory() as tmp:
        from src.seed_control import set_seed
        set_seed(42)

        case_config = {
            "rho": 1000.0, "mu": 0.001, "sigma": 0.072, "R0": 5e-5,
            "k": 1.0, "p_atm": 101325.0, "c_l": 1500.0, "eta_R": 0.0001,
            "epsilon": 1e-5, "frequency_ratio": 1.0,
            "p0": 101325.0, "p_ref": 101325.0,
        }
        from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
        ndparams = dimensional_to_nondimensional_params(case_config)
        t_star = float(ndparams["t_star"])

        model = VanillaPINN(hard_ic=True, hidden_dim=8, num_layers=2)
        tau = torch.linspace(0, 0.1, 50, dtype=torch.float64).reshape(-1, 1)

        def closure():
            r, u = model(tau)
            return torch.mean(r ** 2 + u ** 2)

        result_dir = Path(tmp) / "vanilla" / "B2" / "42"
        result_dir.mkdir(parents=True, exist_ok=True)

        trainer = Trainer(model=model, loss_fn=closure, lr=1e-2, checkpoint_dir=str(result_dir / "checkpoints"))
        trainer.train_adam(closure, n_iterations=10)

        trainer.save_checkpoint(str(result_dir / "checkpoints" / "final.pt"))

        with torch.no_grad():
            tau_eval = torch.linspace(0, 0.1, 50).reshape(-1, 1)
            r_final, u_final = model(tau_eval)

        from src.evaluation.collapse_metrics import full_report
        ref_t = np.linspace(0, 0.1, 50)
        ref_R = np.ones_like(ref_t)
        ref_V = np.zeros_like(ref_t)
        report = full_report(
            pred_t=tau_eval.numpy().flatten(),
            pred_R=r_final.numpy().flatten(),
            pred_V=u_final.numpy().flatten(),
            ref_t=ref_t, ref_R=ref_R, ref_V=ref_V,
            ref_t_c=0.05, R_min_event=0.5,
        )

        metrics_path = result_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        assert (result_dir / "checkpoints" / "final.pt").exists()
        assert metrics_path.exists()
        assert report["windows"]["global"]["relative_L2_R"] is not None
