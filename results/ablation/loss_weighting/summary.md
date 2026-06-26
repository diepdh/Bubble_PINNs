# Loss Balancing Strategy Comparison (T015)
## Setup
- Synthetic two-component loss
- 3000 steps
## Final Weights (higher = more attention)
| Balancer | kinematic_residual | dynamic_residual |
|----------|-------------------|------------------|
| FixedWeights | 1.0000 | 1.0000 |
| GradientNorm | 25141.3832 | 0.5000 |
| Uncertainty | 430.5803 | 9.5389 |
| SoftAdapt | 0.5003 | 0.4997 |
| AugmentedLagrangian | 0.6990 | 9.9934 |

## Observations
- GradientNorm increases weight for stubborn (slow-converging) losses
- SoftAdapt focuses on recent loss change rates
- AugmentedLagrangian monotonically increases weights with cumulative penalty
- Uncertainty learns adaptive noise parameters
- FixedWeights keeps constant ratio regardless of dynamics
- All align with DiagnosticLogger schema keys
