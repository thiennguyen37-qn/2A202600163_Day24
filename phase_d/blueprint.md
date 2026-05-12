# Bản Thiết Kế Hệ Thống RAG Đánh Giá & Guardrail Cho Môi Trường Production

## 1. Service Level Objectives (SLOs) — Mục Tiêu Chất Lượng Dịch Vụ

| SLO | Mục tiêu | Cách đo | Hành động khi vi phạm |
|-----|---------|---------|----------------------|
| p50 latency đầu cuối | < 2.000 ms | Đo mỗi request | Cảnh báo Ops |
| p95 latency đầu cuối | < 5.000 ms | Cửa sổ 1 giờ | Gọi on-call |
| p99 latency đầu cuối | < 10.000 ms | Cửa sổ 1 giờ | Tự động mở incident |
| Độ chính xác input guard | >= 90% | Đánh giá hàng tuần | Tinh chỉnh lại guardrail |
| Độ chính xác output guard | >= 95% | Đánh giá hàng tuần | Tinh chỉnh lại guardrail |
| RAGAS faithfulness | >= 0.75 | Kiểm tra mỗi lần merge CI/CD | Chặn merge |
| RAGAS answer_relevancy | >= 0.70 | Kiểm tra mỗi lần merge CI/CD | Chặn merge |
| Uptime | >= 99.5% | Cửa sổ hàng tháng | Gọi on-call |
| PII redaction recall | >= 99% | Kiểm tra hàng tháng | Sửa ngay lập tức |

---

## 2. Kiến Trúc Hệ Thống

```
                        +------------------+
   Người dùng / Client  |   API Gateway    |  <- Rate limiting, xác thực
                        +--------+---------+
                                 |
                    +------------v-----------+
                    |   Input Guardrail      |
                    |   (1) PII Redactor     |  <- Presidio + VN regex
                    |   (2) Scope Validator  |  <- Rule-based + LLM judge
                    |   (3) Injection Guard  |  <- Regex patterns
                    +------------+-----------+
                                 | (bị chặn -> trả thông báo lỗi)
                    +------------v-----------+
                    |   RAG Pipeline         |
                    |   (1) FAISS Retriever  |  <- k=5, cosine sim
                    |   (2) LLM Generator    |  <- NVIDIA NIM
                    +------------+-----------+
                                 |
                    +------------v-----------+
                    |   Output Guardrail     |
                    |   (1) PII Leak Check   |  <- Regex
                    |   (2) Safety Check     |  <- LLM judge
                    +------------+-----------+
                                 |
                    +------------v-----------+
                    |   Evaluation Monitor   |  <- Bất đồng bộ, mỗi N request
                    |   RAGAS metrics        |
                    |   Drift detection      |
                    +------------+-----------+
                                 |
                        Trả lời người dùng
```

### Chi Tiết Từng Thành Phần

| Thành phần | Công nghệ | Fallback |
|-----------|-----------|---------|
| PII Redaction | Presidio (en_core_web_sm) + VN regex | Chỉ dùng regex |
| Scope Validation | Keyword rules + NVIDIA NIM LLM | Cho phép nếu không chắc |
| Injection Detection | Regex patterns (không cần LLM) | Chặn khi khớp |
| Vector Retrieval | FAISS (k=5, cosine) | Context rỗng -> "không có thông tin" |
| Answer Generation | NVIDIA NIM llama-3.1-8b-instruct | Retry 3 lần, sau đó báo lỗi |
| Output Safety | Regex + NVIDIA NIM LLM judge | Cho phép nếu LLM lỗi |
| Evaluation | Custom RAGAS (faithfulness, AR, CP, CR) | Bỏ qua, ghi log lỗi |
| Monitoring | Prometheus + Grafana | Ghi log ra file |

---

## 3. Giám Sát & Playbook Xử Lý Sự Cố

### 3.1 Các Metrics Cần Theo Dõi

```
rag_request_total{status="allowed|blocked|error"}      Counter (bộ đếm request)
rag_latency_ms{component="pii|guard|rag|output"}       Histogram (phân phối latency)
rag_guardrail_blocked{reason="injection|scope|output"} Counter (lý do bị chặn)
ragas_faithfulness_score                               Gauge (trung bình trượt)
ragas_answer_relevancy_score                           Gauge (trung bình trượt)
pii_entities_detected_total{type="phone|email|..."}    Counter (PII phát hiện được)
```

### 3.2 Quy Tắc Cảnh Báo (Alert Rules)

```yaml
# Quy tắc alert cho Prometheus

- alert: HighLatencyP95
  expr: histogram_quantile(0.95, rag_latency_ms) > 5000
  for: 5m
  severity: warning
  message: "RAG p95 latency vượt SLO 5s trong 5 phút liên tục"

- alert: LowFaithfulness
  expr: ragas_faithfulness_score < 0.70
  for: 30m
  severity: critical
  message: "RAGAS faithfulness giảm dưới ngưỡng 0.70"

- alert: HighBlockRate
  expr: rate(rag_guardrail_blocked[5m]) / rate(rag_request_total[5m]) > 0.5
  for: 2m
  severity: warning
  message: "Hơn 50% request bị chặn -- có thể guardrail cấu hình sai"

- alert: PIILeakDetected
  expr: increase(pii_entities_detected_total{component="output"}[1h]) > 0
  severity: critical
  message: "Phát hiện PII trong output RAG -- cần điều tra ngay"
```

### 3.3 Playbook Xử Lý Sự Cố

**Sự cố: RAGAS faithfulness < 0.70**
1. Kiểm tra tài liệu trong thư mục `data/` có được cập nhật gần đây không -- re-index nếu có thay đổi
2. Xem `failure_analysis.md` để xác định nhóm lỗi chiếm ưu thế
3. Nếu là C1 (retrieval): tăng k, kiểm tra tính toàn vẹn của FAISS index
4. Nếu là C2 (hallucination): tăng cường system prompt, thêm context grounding
5. Chạy `scripts/run_eval.py --threshold faithfulness=0.75` và sửa trước khi merge

**Sự cố: Phát hiện PII trong output**
1. Lập tức ghi log request ID và cách ly response đó
2. Kiểm tra `pii_test_results.csv` để xem pattern nào bị bỏ sót
3. Thêm regex pattern cho loại PII mới
4. Chạy lại `phase_c/task_c1_pii.py` để xác nhận fix
5. Rà soát 24h gần nhất các response tương tự

**Sự cố: Tỷ lệ bị chặn cao (> 50%)**
1. Kiểm tra `topic_scope_results.csv` để tìm các false positive pattern
2. Kiểm tra xem NVIDIA API có đang trả về 429 không (khiến LLM guard fail closed)
3. Tạm thời chuyển scope guard sang chỉ dùng rule-based
4. Rà soát và mở rộng danh sách ALLOWED_TOPICS

---

## 4. Phân Tích Chi Phí

### 4.1 Chi Phí API (mỗi 1.000 request)

| Thành phần | Model | Tokens/Request | Chi phí (ước tính) |
|-----------|-------|---------------|-------------------|
| Scope Validation (chỉ khi không chắc) | llama-3.1-8b | ~200 vào + 50 ra | $0.002 |
| RAG Generation | llama-3.1-8b | ~600 vào + 200 ra | $0.008 |
| Output Safety Check | llama-3.1-8b | ~400 vào + 20 ra | $0.004 |
| RAGAS Evaluation (1 trong 100 request) | llama-3.1-8b | ~800 vào + 20 ra | $0.001 |
| Embeddings | nvidia/nv-embedqa-e5-v5 | ~100 tokens | $0.001 |
| **Tổng mỗi 1.000 request** | | | **~$0.016** |

*Giá dựa trên bảng giá NVIDIA NIM công khai tháng Q2/2025. Có thể thay đổi.*

### 4.2 Chiến Lược Tối Ưu Chi Phí

1. **Cache kết quả embedding**: Câu hỏi giống hoặc gần giống sẽ dùng lại kết quả FAISS
   - Tiết kiệm ước tính: 20-30% lời gọi embedding API
2. **Bỏ qua output guard cho response ít rủi ro**: Nếu input được cho phép và câu trả lời ngắn (<100 tokens), bỏ qua LLM output check
   - Tiết kiệm ước tính: 40% lời gọi LLM cho output guard
3. **Đánh giá RAGAS theo batch**: Chạy RAGAS bất đồng bộ trên 5% traffic thay vì mỗi request
   - Hiện tại: đã triển khai bất đồng bộ
4. **Rate limit theo người dùng**: Giới hạn 100 request/ngày/người để tránh lạm dụng và chi phí đột biến
5. **Dùng model nhỏ hơn cho kiểm tra nhị phân**: Thay llama-3.1-8b bằng model nhỏ hơn cho các quyết định SAFE/UNSAFE

### 4.3 Chi Phí Hạ Tầng (Hàng Tháng, Quy Mô Trung Bình)

| Tài nguyên | Cấu hình | Chi phí/tháng |
|-----------|---------|--------------|
| App Server | 2 vCPU, 4GB RAM | $40 |
| Vector DB (FAISS in-memory) | Dùng chung với app server | $0 |
| Monitoring (Prometheus/Grafana) | 1 vCPU, 2GB RAM | $20 |
| Lưu trữ (logs, kết quả eval) | 50GB | $5 |
| NVIDIA NIM API (100K req/tháng) | Tính theo token sử dụng | $160 |
| **Tổng** | | **~$225/tháng** |

---

## 5. Triển Khai & CI/CD

### 5.1 Eval Gate (GitHub Actions)

```yaml
# .github/workflows/eval-gate.yml
on: [push, pull_request]
jobs:
  eval-gate:
    steps:
      - name: Chạy đánh giá RAGAS
        run: python scripts/run_eval.py --threshold faithfulness=0.75 answer_relevancy=0.70
      - name: Chạy kiểm thử guardrail
        run: python phase_c/task_c3_adversarial.py
      - name: Chặn nếu regression
        if: exit code != 0
        run: exit 1
```

### 5.2 Chiến Lược Versioning

- Mỗi lần cập nhật RAG pipeline sẽ tăng biến môi trường `PIPELINE_VERSION`
- Kết quả RAGAS được gắn tag theo phiên bản pipeline để theo dõi regression
- Các cập nhật quy tắc guardrail phải qua code review và yêu cầu tỷ lệ pass > 90%

---

## 6. Tóm Tắt Các Chế Độ Lỗi

| Chế độ lỗi | Phát hiện | Giảm thiểu |
|-----------|-----------|-----------|
| LLM API ngừng hoạt động | Lỗi 503 trong log | Retry 3 lần; trả về cached answer |
| FAISS index bị hỏng | Context rỗng | Rebuild index từ tài liệu gốc |
| PII trong output | Output guard regex | Chặn và ghi log; cảnh báo bộ phận bảo mật |
| Prompt injection | Regex patterns | Chặn; ghi log IP; rate limit |
| Hallucination tăng đột biến | RAGAS faithfulness giảm | Cảnh báo; tăng cường system prompt |
| Model drift | RAGAS đánh giá hàng tuần | Fine-tune lại hoặc thay model |
| Bão rate limit (429) | Lỗi 429 hàng loạt | Exponential backoff; xếp hàng request |
