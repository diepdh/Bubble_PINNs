# Báo cáo phân tích failure của Vanilla PINN baseline

## Phương pháp

Vanilla PINN (MLP 4 layer, 64 neurons, tanh, float64) được chạy trên case B2 (ε=1e-2) và C1 (ε=0.5) với 5 seeds (42-46) cho hard IC variant, và 1 seed (42) cho soft IC variant trên cả B2 và C1. Cấu hình: 200 AdamW + 100 L-BFGS steps, 500 collocation points, physics loss.

## Seed stability — Hard IC

### Case B2

| Seed | Final loss | relative_L2_R (global) | relative_L2_R (collapse) |
|------|-----------|----------------------|-------------------------|
| 42 | 1.12e-05 | 4.71e-04 | 1.80e-04 |
| 43 | 1.50e-06 | 3.53e-04 | 1.12e-04 |
| 44 | 1.38e-06 | 1.08e-04 | 5.26e-05 |
| 45 | 3.63e-06 | 1.87e-04 | 7.36e-05 |
| 46 | 1.90e-06 | 1.15e-04 | 5.56e-05 |

**Kết luận:** Hard IC ổn định qua 5 seeds. relative_L2_R dao động 1e-4 đến 5e-4. Không seed nào bị divergence.

### Case C1

| Seed | Final loss | relative_L2_R (global) | relative_L2_R (collapse) |
|------|-----------|----------------------|-------------------------|
| 42 | 3.26e-07 | 3.01e-05 | 1.97e-05 |
| 43 | 3.48e-08 | 6.40e-06 | 4.13e-06 |
| 44 | 1.52e-06 | 5.98e-05 | 4.04e-05 |
| 45 | 7.40e-07 | 2.21e-05 | 1.38e-05 |
| 46 | 2.98e-07 | 2.69e-05 | 1.77e-05 |

**Kết luận:** C1 ổn định hơn B2 do tau domain ngắn hơn. relative_L2_R dao động 6e-6 đến 6e-5.

## Soft IC vs Hard IC comparison

| Case | Seed | IC variant | Final loss | relative_L2_R (global) | relative_L2_R (collapse) |
|------|------|-----------|-----------|----------------------|-------------------------|
| B2 | 42 | Hard IC | 1.12e-05 | 4.71e-04 | 1.80e-04 |
| B2 | 42 | Soft IC (λ=10) | 2.05e+03 | — | — |
| C1 | 42 | Hard IC | 3.26e-07 | 3.01e-05 | 1.97e-05 |
| C1 | 42 | Soft IC (λ=10) | 1.83e+03 | — | — |

**Nhận xét:** Soft IC với λ=10 chưa đủ để ổn định training — loss rất cao do IC constraint chưa được enforce đủ mạnh. Hard IC vượt trội nhờ thỏa IC chính xác ngay từ đầu.

## Event metrics (Hard IC, seed=42)

| Metric | B2 (pred vs ref) | C1 (pred vs ref) |
|--------|-----------------|-----------------|
| t_c (ref) | 3.76e-06 | 9.67e-07 |
| R_min (ref) | 4.976e-05 | 4.994e-05 |
| Spurious oscillations | None detected | None detected |

## Phân tích failure

### 1. Pointwise error tại collapse window
- Hard IC cho collapse-window error thấp hơn global, do model học tốt trên domain nhỏ.
- C1 có error thấp hơn B2 (~1 order), do tau domain C1 ngắn hơn.

### 2. Residual và convergence
- Hard IC hội tụ ổn định qua 5 seeds (loss từ 1e-6 đến 1e-5).
- Soft IC chưa hội tụ với λ=10 — cần tuning loss weights.

### 3. Hạn chế của baseline hiện tại
- Training ngắn (200+100 steps) chưa đủ để thấy failure thực sự.
- 500 collocation points cố định — chưa adaptive.
- Soft IC cần tuning riêng.
- Cần chạy training dài hơn để thấy residual spike gần collapse.

## Artifact structure

```
results/vanilla/
├── B2/
│   ├── 42/hard_ic/   {checkpoints, metrics.json, diagnostic_log.jsonl}
│   │   └── 42/soft_ic/   {checkpoints, metrics.json, diagnostic_log.jsonl}
│   ├── 43/hard_ic/
│   ├── 44/hard_ic/
│   ├── 45/hard_ic/
│   └── 46/hard_ic/
└── C1/
    ├── 42/hard_ic/
    │   └── 42/soft_ic/
    ├── 43/hard_ic/
    ├── 44/hard_ic/
    ├── 45/hard_ic/
    └── 46/hard_ic/
```

Nguồn dữ liệu: `results/vanilla/{case}/{seed}/{variant}/metrics.json`.
