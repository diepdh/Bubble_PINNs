# Paper Outline — Collapse-Aware PINNs for Rayleigh-Plesset Bubble Dynamics

## 1. Introduction
- Background: single-bubble dynamics, sonoluminescence, cavitation
- Rayleigh-Plesset equation as standard model
- Challenge: capturing bubble collapse (sharp gradients, stiffness)
- PINNs as mesh-free alternative to classical solvers

## 2. Related Work
- Classical numerical methods for RP (DOP853, Radau)
- Physics-informed neural networks (Raissi et al., 2019)
- Failure modes of vanilla PINNs on stiff ODEs
- Domain decomposition and causal training for PINNs

## 3. Methods
### 3.1 Problem Setup
- Rayleigh-Plesset equation in dimensional and nondimensional form
- First-order system: r, u variables
- Physical parameters and case definitions (A1-C2)

### 3.2 Numerical Reference
- DOP853 integration with stiff-solver validation
- Convergence study, event detection (t_c, R_min, V_max)

### 3.3 PINN Architecture
- MLP with tanh activation, float64
- Hard initial condition enforcement
- Log-radius transform for positivity

### 3.4 Training Strategies (Ablation Ladder)
A1: Nondimensionalization
A2: Hard IC
A3: Log-radius transform
A4: Adaptive collocation sampling
A5: Causal/progressive window training
A6: Temporal domain decomposition
T016: Full pure PINN (all components)
T017: Hybrid PINN (sparse numerical anchors)

### 3.5 Evaluation Metrics
- Relative L2 (global, collapse-window, pre-collapse)
- Event metrics (t_c, R_min, V_max error)
- Interface mismatch (domain decomposition)
- Positivity violations, spurious oscillations
- Seed stability (5 seeds, median/IQR/worst)

## 4. Results
### 4.1 Numerical Reference Validation
- Convergence plots across tolerances
- Cross-validation: DOP853 vs Radau

### 4.2 Ablation Study
- Full ablation matrix (11 variants, 5 seeds)
- Discussion of each ablation step's contribution
- Calibration vs non-calibrated results

### 4.3 Comparison with Literature
- Baseline performance of PINNs on RP equation
- Comparison with classical solver accuracy

## 5. Discussion
- Key design choices and their impact
- Limitations: convergence on stiff cases, required training budget
- Trade-offs: hybrid anchors vs pure PINN
- Reproducibility and open-source contribution

## 6. Conclusion
- Feasibility of PINNs for RP dynamics
- Best configuration: full pure PINN with decomposition + causal + adaptive
- Practical recommendations for future PINN-RP research

## Appendix
- Full config files
- Complete ablation tables with seed counts
- Reproducibility checklist
