# ─── 1. IMPORTS ───────────────────────────────────────────
import tempfile
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pytest

# Import src to ensure that the dtype policy is initialized
import src

# ─── 2. TEST CASES ────────────────────────────────────────

def test_default_dtype():
    """
    Check if the default PyTorch dtype is float64 as configured.
    """
    assert torch.get_default_dtype() == torch.float64

def test_override_prevention():
    """
    Verify that trying to set default dtype to float32 or any other type
    raises an error, and setting to float64 is permitted.
    """
    with pytest.raises(RuntimeError):
        torch.set_default_dtype(torch.float32)
    
    # Verify that setting to float64 is allowed (no-op)
    torch.set_default_dtype(torch.float64)
    assert torch.get_default_dtype() == torch.float64

def test_tensor_creation_dtype():
    """
    Verify that default tensor factories create float64 tensors.
    """
    # Using torch.tensor
    t = torch.tensor([1.0, 2.0, 3.0])
    assert t.dtype == torch.float64
    
    # Factory methods
    assert torch.randn(5).dtype == torch.float64
    assert torch.ones(5).dtype == torch.float64
    assert torch.zeros(5).dtype == torch.float64
    assert torch.eye(3).dtype == torch.float64

def test_network_parameters_dtype():
    """
    Verify that standard neural network layers initialize parameters as float64.
    """
    model = nn.Sequential(
        nn.Linear(1, 64),
        nn.Tanh(),
        nn.Linear(64, 2)
    )
    for p in model.parameters():
        assert p.dtype == torch.float64

def test_forward_and_residual_dtype():
    """
    Verify that forward pass outputs and residuals computed via autograd are float64.
    """
    model = nn.Sequential(
        nn.Linear(1, 64),
        nn.Tanh(),
        nn.Linear(64, 2)
    )
    
    x = torch.randn(10, 1, requires_grad=True)
    y_pred = model(x)
    assert y_pred.dtype == torch.float64
    
    # Compute derivative to simulate a residual
    dy_dx = torch.autograd.grad(
        outputs=y_pred.sum(),
        inputs=x,
        create_graph=True,
        retain_graph=True
    )[0]
    
    assert dy_dx.dtype == torch.float64
    
    # Verify sum
    residual = dy_dx + y_pred.sum()
    assert residual.dtype == torch.float64

def test_optimizer_step_dtype():
    """
    Verify that parameters remain float64 after an optimizer step.
    """
    model = nn.Sequential(
        nn.Linear(1, 10),
        nn.Tanh(),
        nn.Linear(10, 1)
    )
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    x = torch.randn(5, 1)
    y_true = torch.ones(5, 1)
    
    y_pred = model(x)
    loss = torch.mean((y_pred - y_true)**2)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    for p in model.parameters():
        assert p.dtype == torch.float64

def test_numpy_to_torch_conversion():
    """
    Verify that conversions from NumPy float64 result in PyTorch float64 tensors.
    """
    arr_f64 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    
    # From from_numpy
    t_f64 = torch.from_numpy(arr_f64)
    assert t_f64.dtype == torch.float64
    
    # From as_tensor
    t_as = torch.as_tensor(arr_f64)
    assert t_as.dtype == torch.float64
    
    # From torch.tensor
    t_new = torch.tensor(arr_f64)
    assert t_new.dtype == torch.float64

def test_checkpoint_reload_dtype():
    """
    Verify that reloading a saved checkpoint preserves the float64 policy.
    """
    model = nn.Sequential(
        nn.Linear(1, 10),
        nn.Tanh(),
        nn.Linear(10, 1)
    )
    
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "model.pt")
        torch.save(model.state_dict(), ckpt_path)
        
        # Load into a new model
        new_model = nn.Sequential(
            nn.Linear(1, 10),
            nn.Tanh(),
            nn.Linear(10, 1)
        )
        new_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        
        for p in new_model.parameters():
            assert p.dtype == torch.float64
