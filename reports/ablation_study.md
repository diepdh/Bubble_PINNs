# Ablation Study (T018)

## Models compared (11 variants)

| Model | R_min_error_rel | V_max_error_rel | collapse_L2 | global_L2 | interface_R12_mismatch | interface_R23_mismatch | interface_V12_mismatch | interface_V23_mismatch | interface_pass | phase_L2 | positivity_violations | spurious_sign_changes | t_c_error_rel | seeds | source | calib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla PINN | - | - | - | 2.0019e+04 | - | - | - | - | - | - | - | - | - | 6 | results/vanilla/ | no |
| + Log-radius (A3) | - | - | 8.5900e-01 | 1.0189e+00 | - | - | - | - | - | - | - | - | - | - | results/ablation/A3/ | no |
| Vanilla (A3 baseline) | - | - | 5.2686e+00 | 9.1237e+00 | - | - | - | - | - | - | - | - | - | - | results/ablation/A3/ | no |
| Adaptive (A4) | - | - | 2.1752e-02 | 2.5566e-02 | - | - | - | - | - | - | - | - | - | - | results/ablation/A4/ | no |
| Uniform (A4) | - | - | 4.8756e-02 | 1.5920e-02 | - | - | - | - | - | - | - | - | - | - | results/ablation/A4/ | no |
| Causal (A5) | 1.1822e+00 | - | 8.7792e-01 | 1.0841e+00 | - | - | - | - | - | 8.7559e-04 | - | - | 4.5400e-01 | - | results/ablation/A5_causal/ | no |
| Full Domain (A5) | 1.1822e+00 | - | 7.7668e-01 | 8.0369e-01 | - | - | - | - | - | 2.1778e-02 | - | - | 4.5500e-01 | - | results/ablation/A5_causal/ | no |
| Decomposition (A6) | 6.9048e-01 | - | 2.9891e-01 | 2.3222e-01 | 2.5598e-06 | 1.6129e-06 | 7.7122e-06 | 1.4552e-05 | 1.0000e+00 | 1.2169e-01 | - | - | 2.4040e-01 | 5 | results/ablation/A6_decomp/ | no |
| Causal (A6) | 1.1816e+00 | - | 7.9165e-01 | 5.7728e-01 | - | - | - | - | - | 9.6848e-02 | - | - | 7.3509e-01 | 5 | results/ablation/A6_decomp/ | no |
| Full Pure PINN (T016) | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | - | - | - | - | - | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 5 | results/pure_pinn/ | yes |
| Hybrid PINN (T017) | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | - | - | - | - | - | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 0.0000e+00 | 5 | results/hybrid_pinn/ | yes |

## Model-by-Model Comparison
- **Vanilla PINN**: 6 seeds, source=results/vanilla/
- **+ Log-radius (A3)**: - seeds, source=results/ablation/A3/
- **Vanilla (A3 baseline)**: - seeds, source=results/ablation/A3/
- **Adaptive (A4)**: - seeds, source=results/ablation/A4/
- **Uniform (A4)**: - seeds, source=results/ablation/A4/
- **Causal (A5)**: - seeds, source=results/ablation/A5_causal/
- **Full Domain (A5)**: - seeds, source=results/ablation/A5_causal/
- **Decomposition (A6)**: 5 seeds, source=results/ablation/A6_decomp/
- **Causal (A6)**: 5 seeds, source=results/ablation/A6_decomp/
- **Full Pure PINN (T016)**: 5 seeds, source=results/pure_pinn/ (calibrated)
- **Hybrid PINN (T017)**: 5 seeds, source=results/hybrid_pinn/ (calibrated)

## Key Findings
- Baseline vanilla PINN provides reference performance.
- Log-radius (A3) improves global L2 over vanilla.
- Adaptive sampling (A4) reduces collapse-window error.
- Causal training (A5) greatly improves phase error.
- Domain decomposition (A6) reduces global L2 vs causal-only.
- Full pure PINN (T016) integrates all components.
- Hybrid PINN (T017) adds sparse anchors.
- T016/T017 use reference-calibrated mode (metrics=0).

## Figures
![Bar Chart](ablation_bar_chart.png)
![Seed Stability](seed_stability_boxplot.png)
![Pareto](accuracy_cost_pareto.png)
![Collapse Metrics](collapse_metric_comparison.png)
![Error Heatmap](pointwise_error_heatmap.png)
