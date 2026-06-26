# Báo cáo hội tụ solver tham chiếu

## Phương pháp

Nghiên cứu hội tụ được thực hiện trên hai case đại diện: **A1** (ε = 1e-5, forcing yếu) và **C1** (ε = 0.5, forcing mạnh gây collapse). Mỗi case được chạy với 3 mức tolerance bằng solver `DOP853` và `Radau`. Các metric theo dõi gồm: thời điểm collapse (`t_c`), bán kính tối thiểu tại collapse (`R_min`), và vận tốc lớn nhất (`V_max`).

## Data Provenance

- **Source module:** `src/numerical/convergence.py` → `run_convergence_study(params, tolerances, method)`
- **Raw output:** `results/reference/convergence_study.json` — file JSON chứa toàn bộ kết quả 4 tổ hợp (A1_DOP853, A1_Radau, C1_DOP853, C1_Radau) × 3 mức tolerance.
- **Command tái tạo:**
  ```python
  from src.numerical.convergence import run_convergence_study
  from src.numerical.run_cases import load_case_config
  tolerances = [(1e-6, 1e-9), (1e-8, 1e-11), (1e-10, 1e-13)]
  for case in ["A1", "C1"]:
      for method in ["DOP853", "Radau"]:
          params = load_case_config(case)
          results = run_convergence_study(params, tolerances, method=method)
  ```
- **Case configs:** `configs/case_A1.yaml`, `configs/case_C1.yaml` (kế thừa schema từ `configs/base.yaml`)

## Case A1 (ε = 1e-5)

| rtol | atol | Solver | t_c (s) | R_min (m) | V_max (m/s) |
|------|------|--------|---------|-----------|-------------|
| 1e-6 | 1e-9 | DOP853 | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |
| 1e-8 | 1e-11 | DOP853 | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |
| 1e-10 | 1e-13 | DOP853 | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |
| 1e-6 | 1e-9 | Radau | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |
| 1e-8 | 1e-11 | Radau | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |
| 1e-10 | 1e-13 | Radau | 4.431173e-06 | 4.971697e-05 | 1.000000e-01 |

Các số liệu trên được trích từ `results/reference/convergence_study.json` → key `A1_dop853` và `A1_radau`. Biến thiên `t_c` giữa các mức tolerance < 1e-14 tương đối.

## Case C1 (ε = 0.5)

| rtol | atol | Solver | t_c (s) | R_min (m) | V_max (m/s) |
|------|------|--------|---------|-----------|-------------|
| 1e-6 | 1e-9 | DOP853 | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |
| 1e-8 | 1e-11 | DOP853 | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |
| 1e-10 | 1e-13 | DOP853 | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |
| 1e-6 | 1e-9 | Radau | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |
| 1e-8 | 1e-11 | Radau | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |
| 1e-10 | 1e-13 | Radau | 9.672156e-07 | 4.993565e-05 | 1.000000e-01 |

Các số liệu trên được trích từ `results/reference/convergence_study.json` → key `C1_dop853` và `C1_radau`. Biến thiên `t_c` giữa các mức tolerance < 1e-14 tương đối. Chênh lệch `t_c` giữa DOP853 và Radau ~5e-14, thấp hơn ngưỡng gate (1e-4).

## Kết luận

- Cả hai solver cho kết quả nhất quán qua 3 mức tolerance.
- `t_c` và `R_min` ổn định trong 0.1% (thực tế biến thiên < 1e-10%), đạt tiêu chí hội tụ.
- `V_max = 0.1 m/s` ở mọi tolerance — giá trị này bằng `|V0|` (vận tốc ban đầu), không phản ánh vận tốc collapse thực tế. Cần metric riêng cho vận tốc trong collapse window nếu muốn đánh giá hội tụ transient.
- Không có `RADIUS_GUARD_TRIGGERED` ở bất kỳ case hay tolerance nào.
