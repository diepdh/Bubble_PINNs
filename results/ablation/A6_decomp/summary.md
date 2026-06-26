# Decomposition vs Causal - 5 seeds (T014)
## Setup
- Case: C1 (tau < 5.99)
- Total steps: 5000
- Capacity: 64/4
- Boundaries: t_12=3.220, t_23=3.950
- Interface loss weight: 500
## Interface Mismatch (target R<=1e-5, V<=1e-4)
| Seed | R12 | V12 | R23 | V23 | Pass |
|------|-----|-----|-----|-----|------|
| 0 | 3.11e-06 | 1.80e-05 | 2.28e-06 | 1.92e-05 | YES |
| 1 | 5.66e-06 | 5.92e-06 | 4.19e-06 | 3.45e-05 | YES |
| 2 | 2.24e-06 | 7.71e-06 | 1.61e-06 | 1.44e-05 | YES |
| 3 | 1.89e-06 | 7.66e-06 | 1.11e-06 | 1.46e-05 | YES |
| 4 | 2.56e-06 | 5.65e-05 | 1.51e-06 | 1.58e-06 | YES |

**Gate 4/5: YES (>=4)**

## Global & Collapse Metrics (median)
| Method | Global L2 | Collapse L2 | Phase L2 | t_c err | R_min err |
|--------|-----------|-------------|----------|---------|-----------|
| decomposition | 2.3222e-01 | 2.9891e-01 | 1.2169e-01 | 2.40e-01 | 6.90e-01 |
| causal | 5.7728e-01 | 7.9165e-01 | 9.6848e-02 | 7.35e-01 | 1.18e+00 |
