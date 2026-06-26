# Báo cáo tính hợp lệ của mô hình — Wall Mach và cảnh báo

## Wall Mach Number (`M_w`)

Wall Mach number được định nghĩa là `M_w = |V_max| / c_l`, với `c_l = 1500 m/s`. Giá trị `M_w` phản ánh mức độ vi phạm giả định không nén được của mô hình Rayleigh–Plesset. Ngưỡng cảnh báo: `M_w >= 0.1`. Ngưỡng escalate: `M_w >= 0.3`.

**Nguồn dữ liệu:** `results/reference/*.npz` — trường `M_w` (được tính từ `V_max` / `c_l` trong `solve_reference.py`).

## Kết quả

| Case | ε | Solver | M_w_max | Proxy metric |
|------|---|--------|---------|--------------|
| A1 | 1e-5 | DOP853 | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| A1 | 1e-5 | Radau | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| A2 | 1e-4 | DOP853 | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| A2 | 1e-4 | Radau | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| B1 | 1e-3 | DOP853 | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| B1 | 1e-3 | Radau | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| B2 | 1e-2 | DOP853 | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| B2 | 1e-2 | Radau | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| C1 | 0.5 | DOP853 | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |
| C1 | 0.5 | Radau | 6.67e-05 | V_max = `|V0|` = 0.1 m/s |

## Hạn chế của proxy metric hiện tại

Giá trị `V_max` đang được lấy từ `solve_reference.py` — metric này ghi nhận vận tốc lớn nhất trên toàn bộ trajectory. Với các case hiện tại, `V_max` bằng đúng `|V0| = 0.1 m/s` (vận tốc ban đầu tại t=0), không phản ánh vận tốc thực tế tại thời điểm collapse. Do đó:

1. `M_w` hiện tại là proxy metric dựa trên initial condition, không phải collapse velocity.
2. Nếu vận tốc collapse thực tế lớn hơn `V0` đáng kể (dự kiến với ε lớn), `M_w` thực có thể vượt ngưỡng.
3. Cần implement metric `V_max` trong collapse window riêng (sau T008) để có đánh giá `M_w` chính xác cho collapse regime.

## Kết luận thận trọng

- **Chưa có cảnh báo `M_w >= 0.1`** theo proxy metric hiện tại cho bất kỳ case nào (`M_w_max` cao nhất là 6.67e-05, thấp hơn ngưỡng 3 bậc magnitude).
- **Tuy nhiên**, metric hiện tại có giới hạn vì `V_max` bị chi phối bởi initial condition. Cần collapse-aware `V_max` trước khi kết luận validity cho collapse regime.
- Với mục đích của các case hiện tại (ground truth cho PINN training), không có dấu hiệu vi phạm giả định không nén được ở mức độ cần escalate (`M_w >= 0.3`).
