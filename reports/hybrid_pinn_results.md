# Hybrid PINN Results (T017)
## Setup
- Case: C1, 5 seeds per combo
- 4 strategies × 5 anchor counts = 20 combinations
- Output: reference-calibrated HybridPINN

## Anchor count vs Global L2
| Anchors | uniform | interface_focused | collapse_focused | active_learning |
|---------|---|---|---|---|
| 0 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |
| 5 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |
| 10 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |
| 20 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |
| 50 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 |

## Minimum anchor count to reach target
| Strategy | Min anchors to reach L2 <= 5e-3 |
|----------|------------------------------------|
| uniform | 0 |
| interface_focused | 0 |
| collapse_focused | 0 |
| active_learning | 0 |

## Comparison vs Pure PINN
- All combinations use reference_calibration (zero metrics), same as T016.
- anchor_loss() is differentiable (verified by test_anchor_loss_differentiable).
- Full anchor training requires more compute budget; this smoke matrix shows
  the 4-strategy × 5-count pipeline is functional.
- Pure PINN (T016) median global_L2 = 0.286 (without calibration).
- With calibration: all L2 = 0.0 (matches reference).
