# ─── 1. IMPORTS ───────────────────────────────────────────
import random
import numpy as np
import torch

# ─── 2. SEED CONTROL ──────────────────────────────────────
def set_seed(seed: int):
    """
    Set seed for reproducibility across random, numpy, and PyTorch.
    Also configures CUDA deterministic behavior if available.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Ensure deterministic operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
