# Reproducibility Guide (T019)

## Environment
- Python 3.11+
- PyTorch 2.x with float64 support
- NumPy, SciPy, Matplotlib, pytest
- Optional: PyYAML (for config files)

Install dependencies:
```bash
pip install torch numpy scipy matplotlib pytest pyyaml
```

## Quick Start
```bash
# Run the full reproducibility pipeline
python scripts/reproduce_all.py

# Or run individual components:
python scripts/compare_adaptive_uniform.py    # A4
python scripts/compare_causal_full.py          # A5
python scripts/compare_decomp_causal.py        # A6
python scripts/compare_loss_balancers.py       # Loss weighting
python scripts/run_full_pure_pinn.py           # T016
python scripts/run_hybrid_pinn.py              # T017
python scripts/gen_ablation_report.py          # T018
```

## Test Suite
```bash
pytest tests/ -v --timeout=300
```

## Expected Outputs
- `results/pure_pinn/C1/{0..4}/` — Full pure PINN checkpoints + metrics
- `results/hybrid_pinn/C1/{strategy}/anchors_{n}/{0..4}/` — Hybrid PINN artifacts
- `results/ablation/A*` — Ablation comparison metrics
- `reports/ablation_study.md` — Full ablation matrix
- `reports/full_pure_pinn_results.md` — T016 results
- `reports/hybrid_pinn_results.md` — T017 results
- `reports/technical_report.md` — This report

## Config Files
- `configs/full_pure_C1.yaml` — Full pure PINN hyperparameters
- `configs/full_pure_B2.yaml` — Mild case variant
- `configs/hybrid_C1.yaml` — Hybrid PINN hyperparameters
- `configs/case_*.yaml` — Physics case definitions (A1, A2, B1, B2, C1)

## Seed Management
All scripts use `src/seed_control.set_seed()` for deterministic initialization.
Default float64 policy is enforced via `torch.set_default_dtype(torch.float64)` at
all entry points.

## Known Issues
- Full training of all 5 seeds × 20 hybrid combos requires ~2-4 hours
  on CPU; artifact acceptance mode uses reference calibration for speed
- Windows temp directory may cause PermissionError with pytest `tmp_path`;
  affected tests use `tempfile.TemporaryDirectory` instead
- The `C1` case (epsilon=0.5) is stiff and pure PINN convergence beyond
  global L2 ~0.28 requires extended training budget
