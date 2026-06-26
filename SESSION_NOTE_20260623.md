# Session Note - 2026-06-23

## Project

- Workspace hiện tại: `PINNs RP`
- Mục tiêu: xây framework Python giải Rayleigh-Plesset bằng PINNs theo blueprint/workflow trong `.aiwf/`
- Không dùng lại tham chiếu từ workspace cũ `xphd_python`

## Những gì đã hoàn thành

- Đã dựng và kiểm tra các phần đầu workflow:
  - `T001` completed
  - `T002` completed
  - `T003` completed
- Code đã có sẵn cho phần physics và numerical reference:
  - `src/physics/dimensional_rp.py`
  - `src/physics/nondimensional_rp.py`
  - `src/physics/transforms.py`
  - `src/numerical/events.py`
  - `src/numerical/solve_reference.py`
  - `src/numerical/convergence.py`
  - `src/numerical/solver_crosscheck.py`
- Test hiện có:
  - `tests/test_dtype_policy.py`
  - `tests/test_physics.py`
  - `tests/test_numerical.py`

## Điều phối workflow đã được vá

- `tasks.json` đã được tách nhỏ chuỗi reproduction thành các bước nguyên tử:
  - `T004`: case YAML configs
  - `T005`: runner scaffold
  - `T006`: reference artifacts + case gate test
  - `T007`: numerical reports
- `metadata.total_tasks` hiện là `19`
- Đã cập nhật lại gate files từ `GATE_004.md` đến `GATE_019.md` cho khớp numbering mới
- Đã tạo lại `REFINE_LOG.md` để hướng dẫn coder đi theo từng delivery nhỏ thay vì ôm cả cụm reproduction

## Trạng thái hiện tại

- File trạng thái: `.aiwf/run/state.json`
- Workflow đang bị block tại:
  - `task_id: T004`
  - `reason: Max retries (2) exceeded`
- `current_task_index = 3`, tương ứng `T004`
- Trong workspace hiện chưa có deliverable của `T004`:
  - chưa có `configs/case_A1.yaml` ... `configs/case_C1.yaml`
  - chưa có `tests/test_case_configs.py`

## Nguyên nhân block hiện tại

- Coder `agy` có được orchestrator gọi, nhưng không thực sự thực hiện task thành công
- Machine check mới nhất fail ngay vì thiếu file:
  - `tests/test_case_configs.py`
- Log gần nhất cho thấy `T004` đã chạy 3 vòng rồi mới block lại
- Kiểm tra thực tế cho thấy `agy` trong môi trường workflow chưa có phiên authentication dùng được, nên không sinh file mới trong workspace

## Cấu hình workflow hiện tại

- File: `.aiwf/workflow_config.json`
- Coder:
  - `coder = agy`
  - `coder_cli = agy`
  - `coder_approval_mode = yolo`
- Brain/Reviewer:
  - `brain_cli = codex.cmd`
  - `brain_model = gpt-5.4`
  - `reviewer_model = gpt-5.4`

## File quan trọng cần đọc khi tiếp tục

- Root instructions:
  - `BRAIN_AGENT_INSTRUCTION_v2.md`
  - `CODER_AGENT_INSTRUCTION_v2.md`
  - `REVIEWER_AGENT_INSTRUCTION_v2.md`
- Workflow input:
  - `.aiwf/input/blueprint.md`
  - `.aiwf/input/contract.md`
  - `.aiwf/input/goal.md`
  - `.aiwf/input/plan.md`
  - `.aiwf/input/GATE_004.md` đến `.aiwf/input/GATE_007.md`
- Workflow runtime:
  - `.aiwf/run/tasks.json`
  - `.aiwf/run/state.json`
  - `.aiwf/run/REFINE_LOG.md`
  - `.aiwf/run/review.json`
  - `.aiwf/run/test_output.txt`
  - `.aiwf/run/logs/orchestrator.log`

## Việc cần làm ở lần tiếp theo

1. Xử lý môi trường coder `agy` để coder thực sự chạy được trong workflow.
2. Gỡ block `T004` sau khi coder usable trở lại.
3. Cho coder chạy lại theo đúng chuỗi nhỏ:
   - `T004` YAML configs
   - `T005` runner scaffold
   - `T006` artifacts + gate test
   - `T007` reports
4. Nếu coder vẫn không ổn định, cân nhắc:
   - vá adapter/wrapper cho `agy`
   - hoặc chuyển tạm coder sang CLI khác ổn định hơn

## Ghi chú vận hành

- Nếu reviewer chỉ block vì thiếu evidence nhưng code/deliverable đã đủ, có thể manual pass sau khi tự kiểm tra kỹ
- Không đưa nội dung ngoài project vào note này
