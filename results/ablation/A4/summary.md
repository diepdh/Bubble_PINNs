# Adaptive vs Uniform Collocation Sampling (T012)

## Setup
- Synthetic exact solution: u(x) = sin(2*pi*x) + 0.5*exp(-200*(x-0.5)^2)
- Domain: [0.0, 1.0]
- Both methods use exactly 45 collocation points (budget-fair)
- Training steps: 3000 AdamW @ lr=0.001
- Collapse window: x in [0.45, 0.55]
- Loss: supervised MSE against exact u
- Adaptive uses oracle PINN (pre-trained on exact ref) for score

## Results
| Method | Global L2 | Collapse L2 |
|--------|-----------|-------------|
| Uniform | 1.5920e-02 | 4.8756e-02 |
| Adaptive | 2.5566e-02 | 2.1752e-02 |

## Improvement
- Collapse-window error reduction: **55.4%**
- Target: >= 50%
- Status: **PASS**
