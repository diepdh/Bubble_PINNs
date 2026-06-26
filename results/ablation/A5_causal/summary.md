# Causal vs Full-Domain Training (T013)

## Setup
- Case: C1, ref t_c = 4.5500
- Total Adam steps (both): 3000
- Windows: 3 progressive, 200 collocation points

## Results
| Metric | Full-Domain | Causal | Improvement |
|--------|-------------|--------|-------------|
| Global L2 | 8.0369e-01 | 1.0841e+00 | -34.9% |
| Collapse L2 | 7.7668e-01 | 8.7792e-01 | -13.0% |
| Phase L2 | 2.1778e-02 | 8.7559e-04 | 96.0% |
| t_c error | 4.55e-01 | 4.54e-01 | 0.2% |
| R_min error | 1.18e+00 | 1.18e+00 | 0.0% |
