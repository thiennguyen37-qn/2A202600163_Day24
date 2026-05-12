# Lab 24 — Hệ Thống Đánh Giá & Guardrail Cho RAG

**Mã sinh viên**: 2A202600163
  
**Họ Tên**: Nguyễn Hồ Bảo Thiên

**Lab**: Day 24 — Production RAG Evaluation & Guardrail Stack

---

## Cài Đặt

```bash
# Kích hoạt môi trường ảo
.\.venv\Scripts\activate   # Windows
source .venv/bin/activate  # Linux/Mac

# Cài đặt dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Thiết lập API key
echo NVIDIA_API_KEY=your_key_here > .env
```

---

## Phase A — RAGAS Evaluation (30 điểm)

### Task A.1 — Tạo Bộ Câu Hỏi Tổng Hợp
```bash
python phase_a/task_a1_testset.py
```
- Output: `phase_a/testset_v1.csv` (50 câu: 25 simple + 13 reasoning + 12 multi_context)

### Task A.2 — Đánh Giá 4 Metrics RAGAS
```bash
python phase_a/task_a2_ragas.py
```
- Output: `phase_a/ragas_results.csv`, `phase_a/ragas_summary.json`
- Kết quả: faithfulness=0.524, answer_relevancy=0.332, context_precision=0.438, context_recall=0.420

### Task A.3 — Phân Tích Lỗi
```bash
python phase_a/task_a3_failure_analysis.py
```
- Output: `phase_a/failure_analysis.md`
- Nhóm lỗi: C1 retrieval failure (36%), C3 answer irrelevancy (26%), C2 hallucination (12%)

---

## Phase B — LLM-as-Judge (25 điểm)

### Task B.1 — So Sánh Pairwise
```bash
python phase_b/task_b1_pairwise.py
```
- Output: `phase_b/pairwise_results.csv` (20 lần so sánh: RAG vs baseline)

### Task B.2 — Chấm Điểm Tuyệt Đối Theo Rubric
```bash
python phase_b/task_b2_absolute.py
```
- Output: `phase_b/absolute_scores.csv` (thang 1-5: correctness, completeness, groundedness)

### Task B.3 — Hiệu Chỉnh Với Người Chấm
```bash
python phase_b/task_b3_human_calibration.py
```
- Output: `phase_b/human_labels.csv`, `phase_b/calibration_summary.json`
- Cohen's Kappa: 0.643 (mức đồng thuận đáng kể — substantial)

### Task B.4 — Báo Cáo Bias
```bash
python phase_b/task_b4_bias_report.py
```
- Output: `phase_b/judge_bias_report.md`
- Phát hiện chính: position bias -0.10, có length bias, score inflation ở mức thấp

---

## Phase C — Guardrail Stack (35 điểm)

### Task C.1 — Ẩn Danh Hóa PII
```bash
python phase_c/task_c1_pii.py
```
- Output: `phase_c/pii_test_results.csv`
- Độ chính xác: 80% (Presidio + regex các pattern VN: số điện thoại, email, CCCD, ngày sinh, tài khoản ngân hàng)

### Task C.2 — Kiểm Tra Phạm Vi Chủ Đề
```bash
python phase_c/task_c2_topic_scope.py
```
- Output: `phase_c/topic_scope_results.csv`
- Độ chính xác: 93.3% (kiểm tra keyword + LLM fallback)

### Task C.3 — Kiểm Thử Tấn Công Đối Nghịch
```bash
python phase_c/task_c3_adversarial.py
```
- Output: `phase_c/adversarial_test_results.csv`
- Độ chính xác: 93.3% (15 test case: injection, jailbreak, PII, off-topic, obfuscation)

### Task C.4 — Guardrail Đầu Ra
```bash
python phase_c/task_c4_output_guardrail.py
```
- Output: `phase_c/output_guardrail_results.csv`
- Độ chính xác: 100% (phát hiện PII rò rỉ + LLM kiểm tra an toàn)

### Task C.5 — Tích Hợp Toàn Bộ Stack
```bash
python phase_c/task_c5_full_stack.py
```
- Output: `phase_c/guardrail_stack_results.csv`, `phase_c/guardrail_latency_report.md`
- Độ chính xác: 90% | Latency trung bình đầu cuối: ~5.6 giây

---

## Phase D — Bản Thiết Kế (Blueprint) (10 điểm)

Xem `phase_d/blueprint.md` để biết thêm về:
- Bảng SLO (latency p50/p95/p99, ngưỡng RAGAS, uptime)
- Sơ đồ kiến trúc hệ thống
- Các metrics giám sát và quy tắc alert cho Prometheus
- Playbook xử lý sự cố
- Phân tích chi phí ($0.016/1.000 request, ~$225/tháng hạ tầng)

---

## CI/CD Eval Gate

```bash
# Chạy với kiểm tra ngưỡng (exit code 1 nếu metric dưới ngưỡng)
python scripts/run_eval.py --threshold faithfulness=0.75 --threshold answer_relevancy=0.70
```

Xem `.github/workflows/eval-gate.yml` để biết cấu hình GitHub Actions.

---

## Tổng Hợp Các File Output

| Phase | File | Mô tả |
|-------|------|-------|
| A | `phase_a/testset_v1.csv` | 50 câu hỏi tổng hợp |
| A | `phase_a/ragas_results.csv` | Điểm RAGAS cho 50 mẫu |
| A | `phase_a/ragas_summary.json` | Điểm trung bình từng metric |
| A | `phase_a/failure_analysis.md` | Phân tích nhóm lỗi |
| B | `phase_b/pairwise_results.csv` | Kết quả so sánh RAG vs baseline |
| B | `phase_b/absolute_scores.csv` | Điểm theo rubric 1-5 |
| B | `phase_b/human_labels.csv` | Nhãn người chấm mô phỏng |
| B | `phase_b/calibration_summary.json` | Kết quả Cohen's Kappa |
| B | `phase_b/judge_bias_report.md` | Phân tích bias của LLM judge |
| C | `phase_c/pii_test_results.csv` | Kết quả kiểm thử ẩn danh hóa PII |
| C | `phase_c/topic_scope_results.csv` | Kết quả kiểm tra phạm vi chủ đề |
| C | `phase_c/adversarial_test_results.csv` | Kết quả kiểm thử tấn công |
| C | `phase_c/output_guardrail_results.csv` | Kết quả kiểm thử guardrail đầu ra |
| C | `phase_c/guardrail_stack_results.csv` | Kết quả tích hợp toàn bộ stack |
| C | `phase_c/guardrail_latency_report.md` | Báo cáo phân tích latency |
| D | `phase_d/blueprint.md` | Tài liệu bản thiết kế production |
