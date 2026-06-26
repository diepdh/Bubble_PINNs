# ─── 1. IMPORTS ───────────────────────────────────────────
import os
import yaml
import torch

# ─── 2. DTYPE POLICY ENFORCEMENT ──────────────────────────
# Set default tensor type to float64
torch.set_default_dtype(torch.float64)

# Keep reference to the original function to avoid infinite recursion
_original_set_default_dtype = torch.set_default_dtype

def strict_set_default_dtype(d):
    """
    Hook to prevent silent override of default dtype to something other than float64.
    """
    if d != torch.float64:
        raise RuntimeError(
            f"Dtype policy violation: attempt to set default dtype to {d}. "
            f"Only torch.float64 is allowed in this project."
        )
    _original_set_default_dtype(d)

# Override the PyTorch set_default_dtype method
torch.set_default_dtype = strict_set_default_dtype

# ─── 3. CONFIG LOADING ────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
BASE_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "base.yaml")

def load_config(config_path=BASE_CONFIG_PATH):
    """
    Loads YAML config parameters.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

# Load baseline config
base_config = load_config()
