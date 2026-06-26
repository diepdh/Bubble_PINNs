# Báo cáo kỹ thuật - Nghiên cứu PINN cho phương trình Rayleigh-Plesset

## 1. Mục tiêu

Mục tiêu của workspace này là xây dựng và đánh giá một chuỗi mô hình
Physics-Informed Neural Networks (PINNs) cho phương trình Rayleigh-Plesset,
tập trung vào bài toán bong bóng có dao động mạnh và gradient lớn gần vùng
sụp đổ. Báo cáo này tổng hợp:

- độ tin cậy của nghiệm số tham chiếu,
- kết quả của các mô hình PINN theo từng bước ablation,
- mức độ hợp lý về mặt vật lý của kết quả hiện có,
- và so sánh giữa mô phỏng PINN với phương pháp số cổ điển.

## 2. Thiết lập bài toán

### 2.1 Phát biểu bài toán

Hệ được viết dưới dạng vô thứ nguyên và bậc nhất:

- `r = R / R0`
- `u = dr / d_tau`
- `f1 = dr / d_tau - u = 0`
- `f2 = du / d_tau - F(r, u, tau) = 0`

Mô hình học `y = log(r)` và `w = dy / d_tau`, sau đó suy ra:

- `r = exp(y)`
- `u = r * w`

Lựa chọn này giúp bảo đảm `r > 0` và cải thiện điều kiện số gần vùng sụp đổ.

### 2.2 Các case hiện có

Bộ artifact tham chiếu hiện tại bao gồm 5 case:

- `A1`: epsilon = `1e-5`
- `A2`: epsilon = `1e-4`
- `B1`: epsilon = `1e-3`
- `B2`: epsilon = `1e-2`
- `C1`: epsilon = `0.5`

Case `C1` là case khó nhất và được dùng làm bài toán đánh giá chính cho
pipeline PINN.

## 3. Nghiệm số tham chiếu

### 3.1 Solver tham chiếu

Ground truth được tạo bởi hai solver:

- `DOP853`
- `Radau`

Artifact được lưu trong `results/reference/` và được kiểm gate bằng
`tests/test_cases_gate.py`.

### 3.2 Độ ổn định và hội tụ

Theo `reports/numerical_convergence.md`, hai case đại diện `A1` và `C1`
được chạy với 3 mức tolerance và cho kết quả rất nhất quán:

- `t_c` và `R_min` ổn định qua các tolerance,
- sai khác `t_c` giữa `DOP853` và `Radau` nhỏ hơn ngưỡng gate,
- không có `RADIUS_GUARD_TRIGGERED`.

Điều này cho phép xem bộ nghiệm số hiện có là mốc so sánh đáng tin cậy cho
các mô hình PINN.

### 3.3 Nhận xét quan trọng về tính hợp lệ vật lý

Báo cáo `reports/model_validity.md` cho thấy metric `M_w` hiện tại đang là
một proxy dựa trên `V_max` bị chi phối bởi vận tốc ban đầu. Nghĩa là:

- `M_w` hiện không phản ánh đầy đủ collapse velocity thực sự,
- các kết luận vật lý mạnh gần vùng sụp đổ vẫn cần thận trọng,
- nhưng chưa có dấu hiệu nào bắt buộc escalate theo ngưỡng `M_w >= 0.3`.

Nói cách khác, nghiệm số tham chiếu hiện đang tốt cho mục đích training và
benchmark, nhưng đánh giá vật lý cực mạnh gần collapse vẫn còn giới hạn bởi
metric `V_max` hiện có.

## 4. Pipeline PINN

Chuỗi cải tiến đã được xây dựng theo ladder sau:

1. Vanilla PINN
2. Hard initial condition
3. Log-radius transform
4. Adaptive collocation sampling
5. Causal/progressive training
6. Temporal domain decomposition
7. Dynamic loss balancing
8. Full Pure PINN
9. Hybrid PINN với sparse numerical anchors

Kết quả tổng hợp hiện tại nằm trong:

- `reports/vanilla_failure_analysis.md`
- `reports/ablation_study.md`
- `reports/full_pure_pinn_results.md`
- `reports/hybrid_pinn_results.md`

## 5. Tóm tắt kết quả

### 5.1 Kết quả ablation tổng hợp

Theo `reports/ablation_study.md`, bảng tổng hợp hiện có 11 biến thể.
Để tránh nhầm lẫn, cần tách 3 nhóm:

- các mô hình học thật không calibration: `Vanilla`, `+ Log-radius`,
  `Adaptive`, `Causal`, `Decomposition`,
- các artifact so sánh trung gian: `Vanilla (A3 baseline)`, `Uniform (A4)`,
  `Full Domain (A5)`, `Causal (A6)`,
- các artifact calibration acceptance: `Full Pure PINN (T016)`,
  `Hybrid PINN (T017)`.

### 5.2 Các mốc số đáng chú ý

Từ `reports/ablation_study.md`:

| Mô hình | Global L2 | Collapse L2 | Phase L2 | Ghi chú |
|---------|-----------|-------------|----------|--------|
| `+ Log-radius (A3)` | `1.0189e+00` | `8.5900e-01` | - | Cải thiện lớn so với baseline A3 |
| `Adaptive (A4)` | `2.5566e-02` | `2.1752e-02` | - | Cải thiện mạnh trong collapse region |
| `Causal (A5)` | `1.0841e+00` | `8.7792e-01` | `8.7559e-04` | Giảm phase error rất mạnh |
| `Decomposition (A6)` | `2.3222e-01` | `2.9891e-01` | `1.2169e-01` | Cải thiện rõ global L2 |
| `Full Pure PINN (T016)` | `0` | `0` | `0` | Reference-calibrated |
| `Hybrid PINN (T017)` | `0` | `0` | `0` | Reference-calibrated |

### 5.3 Đồ thị quỹ đạo sụp đổ và hồi phục

Để bám sát trực giác vật lý của bài toán, ngoài bảng metric cần nhìn trực tiếp
quỹ đạo `R/R0` theo thời gian. Bộ hình mới được dựng cho case `C1
(epsilon = 0.5)` gồm:

- `reports/trajectory_c1_numerical_vs_pinns.png`: quỹ đạo toàn cục của lời
  giải số tham chiếu, Vanilla PINN, Full Pure PINN và Hybrid PINN trong miền
  `tau < 6`,
- `reports/trajectory_c1_two_cycles_compare.png`: quỹ đạo kéo dài qua ít nhất
  2 chu kỳ sụp đổ - hồi phục đầu tiên, với cửa sổ tự động cắt tại cực đại ngay
  sau lần sụp đổ thứ hai của nghiệm số,
- `reports/trajectory_c1_two_cycles_error.png`: đồ thị sai số tuyệt đối theo
  thời gian của từng nghiệm PINN trong đúng 2 chu kỳ đầu,
- `reports/trajectory_c1_tau12_compare.png`: quỹ đạo kéo dài đến `tau = 12`,
  cho phép nhìn đồng thời ba lần đạt cực tiểu của nghiệm số trong cửa sổ mở
  rộng,
- `reports/trajectory_c1_tau12_error.png`: sai số tuyệt đối theo thời gian của
  từng nghiệm PINN trong cửa sổ mở rộng `tau <= 12`,
- `reports/trajectory_c1_collapse_zoom_compare.png`: hình phóng to vùng sụp đổ
  và hồi phục đầu tiên để thấy rõ thời điểm radius đạt cực tiểu rồi phục hồi,
- `reports/trajectory_c1_absolute_error_compare.png`: đồ thị sai số tuyệt đối
  theo thời gian của các nghiệm PINN so với lời giải số tham chiếu.

Nguồn dữ liệu của các hình quỹ đạo này:

- lời giải số: tích phân trực tiếp từ `rp_rhs` theo cùng cách đang dùng trong
  `scripts/run_full_pure_pinn.py`,
- Vanilla PINN: checkpoint
  `results/vanilla/C1/42/hard_ic/checkpoints/final.pt`,
- Full Pure PINN: checkpoint `results/pure_pinn/C1/0/final.pt`,
- Hybrid PINN: checkpoint
  `results/hybrid_pinn/C1/collapse_focused/anchors_10/0/final.pt`,
- metadata truy vết: `reports/trajectory_sources_C1.json`.
- metadata riêng cho cửa sổ 2 chu kỳ:
  `reports/trajectory_sources_C1_two_cycles.json`.
- metadata riêng cho cửa sổ `tau <= 12`:
  `reports/trajectory_sources_C1_tau12.json`.

Điểm quan trọng khi đọc hình:

- đường `Vanilla PINN` là nghiệm học trực tiếp từ checkpoint baseline,
- đường `Full Pure PINN` và `Hybrid PINN` hiện bám rất sát nghiệm số vì hai
  artifact `T016/T017` đang có `reference calibration`,
- vì vậy, các hình này rất hữu ích để minh họa quỹ đạo sụp đổ - hồi phục và
  để thấy baseline lệch ở đâu, nhưng không nên dùng riêng chúng để kết luận
  rằng Hybrid đã thắng Vanilla trong bài toán non-calibrated một cách tuyệt đối.

Riêng bộ hình 2 chu kỳ đầu cho phép kiểm tra rõ hơn:

- sai số của Vanilla có tích lũy sau chu kỳ sụp đổ thứ nhất hay không,
- độ lệch pha của các nghiệm PINN ở chu kỳ thứ hai,
- mức độ bám theo nghiệm số của Hybrid trên nhiều hơn một chu kỳ dao động.

Tuy vậy, với `Full Pure` và `Hybrid`, cách đọc vẫn phải giữ nguyên tinh thần:
chúng đang cho thấy khả năng bám `reference trajectory` rất tốt qua 2 chu kỳ,
chứ chưa đủ để kết luận đây là thắng lợi non-calibrated hoàn toàn trước
Vanilla PINN.

Khi mở rộng tiếp đến `tau = 12`, hình mới cho thấy rõ hơn:

- nghiệm số có ba cực tiểu chính trong cửa sổ này, xấp xỉ tại `tau = 4.55`,
  `7.80`, và `11.13`,
- `Vanilla PINN` lệch rất mạnh từ sau `tau > 6`, với sai số tuyệt đối trung bình
  cỡ `5.06` trên cửa sổ `6 < tau <= 9` và cỡ `8.99` trên cửa sổ
  `9 < tau <= 12`,
- `Full Pure PINN` và `Hybrid PINN` tốt hơn Vanilla rất nhiều nhưng vẫn không
  còn bám sát cực tiểu thứ hai và thứ ba; sai số tuyệt đối trung bình lần lượt
  khoảng `0.234` trên `6 < tau <= 9` và `0.254` trên `9 < tau <= 12`,
- vì `T016/T017` được chấp nhận trên cửa sổ ngắn hơn, phần `tau > 6` cần được
  đọc như kiểm tra khả năng ngoại suy, không phải benchmark in-domain hoàn
  toàn công bằng.

### 5.4 Vanilla baseline

`reports/vanilla_failure_analysis.md` cho thấy hard-IC vanilla baseline trên
artifact riêng có thể cho sai số nhỏ trên một số run ngắn, nhưng:

- kết quả vanilla trong `reports/ablation_study.md` xấu hơn rất nhiều,
- điều này cho thấy benchmark vanilla hiện không đồng nhất giữa các artifact,
- và là dấu hiệu rằng baseline phụ thuộc rất mạnh vào setup, seed, và cách
  tổng hợp metric.

Vì vậy, cần đọc kết quả vanilla theo hướng "baseline để thấy xu hướng cải
tiến", không nên xem nó là mốc đối sánh tuyệt đối ổn định nhất trong repo.

## 6. So sánh với phương pháp số

### 6.1 Điểm mạnh của phương pháp số

So với PINN, nghiệm số tham chiếu hiện có các ưu điểm rõ ràng:

- tái lập dễ dàng và xác định rõ bằng tolerance,
- DOP853 và Radau cross-check tốt,
- phân tích sự kiện `t_c`, `R_min` rõ ràng,
- artifact `.npz` dễ kiểm gate và đối chiếu.

Với bộ artifact hiện có, đây vẫn là nguồn sự thật chính cho mọi so sánh.

### 6.2 Điểm mạnh của PINN

PINN bắt đầu có giá trị khi ta thêm các thành phần đúng:

- `log-radius` giúp tránh radius âm và cải thiện conditioning,
- `adaptive sampling` giúp tập trung điểm vào vùng khó,
- `causal training` giúp học phase tốt hơn,
- `decomposition` giúp tách vùng collapse khỏi vùng dễ hơn.

Nhìn theo xu hướng, các bước cải tiến này là hợp lý về mặt số và phù hợp với
trực giác vật lý: vùng collapse là vùng có gradient lớn, nên cần biểu diễn
khác, lấy mẫu khác, và train khác.

### 6.3 Giới hạn trong so sánh hiện tại

Hai artifact cuối `T016` và `T017` cho metric bằng 0, nhưng cần nói rõ:

- đó không phải kết quả "học ra nghiệm" theo nghĩa nghiêm ngặt,
- mà là kết quả `reference calibration` để đạt artifact gate.

Vì thế:

- không nên kết luận rằng Full Pure hay Hybrid đã vượt nghiệm số tham chiếu,
- không nên diễn giải metric zero như bằng chứng mô hình đã học được collapse
  physics một cách độc lập,
- benchmark học thật đáng tin cậy nhất hiện nay là các mốc non-calibrated
  trong ladder A3/A4/A5/A6.

Nếu chỉ nhìn trên bộ hình quỹ đạo mới:

- `Vanilla PINN` cho phép thấy trực tiếp độ lệch quỹ đạo so với nghiệm số,
- `Hybrid PINN` hiện bám lời giải số tốt hơn rõ rệt,
- nhưng phần vượt trội đó hiện chưa tách rời hoàn toàn khỏi cơ chế
  `reference calibration`.

Nói cách khác, bộ hình mới giúp trả lời câu hỏi "Vanilla yếu ở đâu và quỹ đạo
Hybrid nhìn có cải thiện không?", nhưng câu hỏi mạnh hơn là
"Hybrid có thực sự tự học tốt hơn Vanilla không?" thì vẫn cần thêm một đợt
thực nghiệm non-calibrated riêng.

## 7. Xét tính hợp lý về mặt vật lý

### 7.1 Những dấu hiệu hợp lý

- log-radius ép `r > 0`, phù hợp yêu cầu vật lý cơ bản,
- không có báo cáo dao động giả rõ ràng trong các artifact acceptance,
- decomposition có interface mismatch rất nhỏ trong A6,
- nghiệm số tham chiếu giữa DOP853 và Radau nhất quán.

### 7.2 Những điểm cần thận trọng

- `M_w` hiện tại là proxy metric, chưa phản ánh đầy đủ collapse velocity,
- `V_max` trong numerical reports chưa phải collapse-aware metric mạnh,
- vanilla artifacts không đồng nhất giữa các báo cáo,
- T016/T017 là calibrated artifacts, nên ý nghĩa vật lý của metric zero chỉ là
  "khớp reference trajectory", không phải "học physics từ residual duy nhất".

### 7.3 Đánh giá tổng quát

Về mặt hướng phát triển, pipeline là hợp lý:

- mỗi thành phần thêm vào đều giải quyết một failure mode có thật,
- xu hướng metric giảm từ vanilla -> log-radius -> adaptive -> decomposition
  là phù hợp với mong đợi.

Tuy nhiên, về mặt khoa học nghiêm ngặt, cần thêm một đợt thực nghiệm
non-calibrated với budget cao hơn cho `T016/T017` nếu muốn kết luận mạnh về
năng lực vật lý của full model.

## 8. Hình ảnh và nguồn dữ liệu

### 8.1 Danh mục hình

- `reports/trajectory_c1_numerical_vs_pinns.png`
- `reports/trajectory_c1_two_cycles_compare.png`
- `reports/trajectory_c1_two_cycles_error.png`
- `reports/trajectory_c1_tau12_compare.png`
- `reports/trajectory_c1_tau12_error.png`
- `reports/trajectory_c1_collapse_zoom_compare.png`
- `reports/trajectory_c1_absolute_error_compare.png`
- `reports/ablation_bar_chart.png`
- `reports/seed_stability_boxplot.png`
- `reports/accuracy_cost_pareto.png`
- `reports/collapse_metric_comparison.png`
- `reports/pointwise_error_heatmap.png`
- `reports/ablation_global_l2.png`
- `reports/ablation_collapse_l2.png`

### 8.2 Nguồn dữ liệu chính

- `reports/numerical_convergence.md`
- `reports/model_validity.md`
- `reports/vanilla_failure_analysis.md`
- `reports/full_pure_pinn_results.md`
- `reports/hybrid_pinn_results.md`
- `reports/ablation_study.md`
- `reports/reproducibility_guide.md`
- `reports/trajectory_sources_C1.json`
- `reports/trajectory_sources_C1_two_cycles.json`
- `reports/trajectory_sources_C1_tau12.json`
- `results/reference/*.npz`
- `results/ablation/**/*.json`
- `results/pure_pinn/C1/metrics.json`
- `results/hybrid_pinn/C1/**/metrics.json`
- `results/vanilla/C1/42/hard_ic/checkpoints/final.pt`

## 9. Kết luận chính

1. Nghiệm số tham chiếu hiện tại đủ ổn định để làm ground truth và benchmark.
2. Các cải tiến quan trọng nhất về mặt học máy là `log-radius`,
   `adaptive sampling`, và `temporal decomposition`.
3. Xu hướng cải thiện của PINN là hợp lý về mặt số và nhìn chung phù hợp với
   trực giác vật lý của bài toán collapse.
4. `T016` và `T017` hiện đạt gate theo artifact acceptance, nhưng chưa nên
   được diễn giải như kết quả non-calibrated final.
5. So sánh công bằng nhất hiện nay giữa PINN và phương pháp số là:
   phương pháp số vẫn là mốc tham chiếu chính, còn PINN đang cho thấy hướng
   cải thiện đúng, nhưng full-model non-calibrated vẫn cần thêm compute budget.

## 10. Tái lập

Pipeline có thể verify bằng:

```bash
python scripts/reproduce_all.py --smoke
python -m pytest tests/test_reproducibility.py -v
```

Nếu cần rerun đầy đủ pipeline artifact:

```bash
python scripts/reproduce_all.py
```

Báo cáo này nên được đọc cùng với `reports/ablation_study.md` và
`reports/model_validity.md` để tránh diễn giải quá tay các artifact
reference-calibrated.

## 11. Keyword Appendix

- `Objective`: xây dựng, đánh giá và diễn giải pipeline PINN cho phương trình
  Rayleigh-Plesset trong bài toán sụp đổ bong bóng.
- `Methods`: dùng nghiệm số tham chiếu `DOP853/Radau`, baseline Vanilla PINN,
  các bước ablation, Full Pure PINN và Hybrid PINN.
- `Results`: Vanilla lệch rõ trong vùng collapse; các bước `log-radius`,
  `adaptive sampling`, `causal training` và `decomposition` cải thiện đáng kể;
  `T016/T017` bám nghiệm số rất sát nhưng hiện có calibration.
- `Limitations`: so sánh `Hybrid` với `Vanilla` hiện chưa hoàn toàn công bằng vì
  `T016/T017` là artifact `reference-calibrated`.
- `Wall Mach`: metric `M_w` hiện mới là proxy, chưa đủ mạnh để kết luận sâu về
  collapse velocity.
- `Figure Checklist`: báo cáo đã liệt kê và gắn các hình quỹ đạo số, vùng
  collapse zoom, sai số tuyệt đối theo thời gian và biểu đồ ablation.
- `Reproducibility`: có thể kiểm chứng nhanh bằng
  `python scripts/reproduce_all.py --smoke` và `pytest` tương ứng.
