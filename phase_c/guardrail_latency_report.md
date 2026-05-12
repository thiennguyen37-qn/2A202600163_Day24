# Báo Cáo Latency của Guardrail Stack

## Kiến Trúc Pipeline

```
Câu hỏi người dùng
  -> PII Redaction        (regex, đồng bộ)
  -> Input Guard          (regex + LLM kiểm tra phạm vi)
  -> RAG Pipeline         (FAISS retrieval + LLM sinh câu trả lời)
  -> Output Safety Check  (regex + LLM judge)
  -> Trả lời người dùng
```

## Phân Tích Latency

| Thành phần | Latency trung bình (ms) | Ghi chú |
|-----------|------------------------|---------|
| PII Redaction | 108.3 | Chỉ dùng regex, gần như tức thì |
| Input Guard | 1425.6 | Rule-based + LLM kiểm tra phạm vi chủ đề |
| RAG Pipeline | 4894.6 | FAISS retrieval + LLM sinh câu trả lời |
| Output Guard | 2262.2 | Rule-based + LLM judge kiểm tra an toàn |
| **Tổng (trung bình)** | **4396.6** | Latency đầu cuối (end-to-end) |

## Hiệu Quả của Guardrail

- Tổng số test case: 10
- Bị chặn ở input: 6/10 (60%)
- Được chuyển đến RAG: 4/10 (40%)
- Độ chính xác: 90.0%

## Tuân Thủ SLO

| SLO | Mục tiêu | Thực tế | Trạng thái |
|-----|---------|---------|-----------|
| p50 latency | < 2000ms | 1263ms | ĐẠT |
| p95 latency | < 5000ms | 13368ms | VI PHẠM |
| p99 latency | < 10000ms | 13457ms | VI PHẠM |
| Độ chính xác guard | >= 80% | 90% | ĐẠT |

## Chi Phí Latency của Guardrail

- Latency RAG thuần: 4895ms
- Overhead của guardrail: 3796ms (86% tổng thời gian)
- Overhead đáng kể -- nên cân nhắc cache kết quả kiểm tra phạm vi chủ đề (topic-scope).

