"""Trainer for Vanilla PINN — AdamW + L-BFGS, checkpoint, early stopping."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: Any,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        lr_warmup_steps: int = 500,
        lbfgs_steps: int = 5000,
        lbfgs_lr: float = 1.0,
        lbfgs_history_size: int = 50,
        checkpoint_dir: str = "checkpoints",
        patience: int = 5,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.loss_fn = loss_fn
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.patience = patience

        self.optimizer_adam = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay,
        )
        self.lr_warmup_steps = lr_warmup_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer_adam,
            lr_lambda=lambda step: min(1.0, step / max(lr_warmup_steps, 1)),
        )
        self.lbfgs_steps = lbfgs_steps
        self.lbfgs_lr = lbfgs_lr
        self.lbfgs_history_size = lbfgs_history_size

        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.best_state: dict[str, Any] = {}

    def train_adam(
        self,
        closure,
        n_iterations: int,
        val_closure=None,
        log_interval: int = 100,
    ) -> dict[str, list[float]]:
        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        for step in range(n_iterations):
            self.optimizer_adam.zero_grad()
            loss = closure()
            loss.backward()
            self.optimizer_adam.step()
            self.scheduler.step()
            history["train_loss"].append(float(loss.detach()))

            if val_closure is not None and step % log_interval == 0:
                with torch.no_grad():
                    val_loss = val_closure()
                history["val_loss"].append(float(val_loss))
                if float(val_loss) < self.best_val_loss:
                    self.best_val_loss = float(val_loss)
                    self.best_state = {
                        k: v.cpu().clone() for k, v in self.model.state_dict().items()
                    }
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.patience:
                        return history
        return history

    def train_lbfgs(
        self,
        closure,
        val_closure=None,
    ) -> None:
        lbfgs = torch.optim.LBFGS(
            self.model.parameters(),
            lr=self.lbfgs_lr,
            max_iter=self.lbfgs_steps,
            history_size=self.lbfgs_history_size,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def lbfgs_closure():
            lbfgs.zero_grad()
            l = closure()
            l.backward()
            return l

        lbfgs.step(lbfgs_closure)

        if val_closure is not None:
            with torch.no_grad():
                val_loss = val_closure()
            if float(val_loss) < self.best_val_loss:
                self.best_val_loss = float(val_loss)
                self.best_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }

    def save_checkpoint(self, path: str, extra: dict | None = None):
        state = {
            "model_state": self.model.state_dict(),
            "optimizer_adam_state": self.optimizer_adam.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_state": self.best_state,
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    def load_checkpoint(self, path: str) -> None:
        state = torch.load(path, weights_only=False)
        self.model.load_state_dict(state["model_state"])
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        self.best_state = state.get("best_state", {})
