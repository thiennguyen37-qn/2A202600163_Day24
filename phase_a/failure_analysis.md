# Báo Cáo Phân Tích Lỗi (Failure Analysis)

## Tóm Tắt
- Tổng số mẫu đánh giá: 50
- Điểm trung bình tổng thể: 0.428
- faithfulness: 0.524
- answer_relevancy: 0.332
- context_precision: 0.438
- context_recall: 0.420

## Định Nghĩa Các Nhóm Lỗi (Failure Clusters)
| Nhóm | Mô tả | Số lượng |
|------|-------|---------|
| C1_retrieval_failure | Context không được truy xuất (CP<0.4 VÀ CR<0.4) -- retriever không tìm được chunks liên quan | 18 |
| C2_hallucination | faithfulness thấp dù context đã có -- LLM tạo ra thông tin không có trong context | 6 |
| C3_answer_irrelevant | Câu trả lời không giải đáp câu hỏi (answer_relevancy<0.4) | 13 |
| C4_partial_failure | Điểm yếu ở tất cả các metrics -- avg<0.55 | 0 |
| OK | Hiệu năng chấp nhận được -- avg>=0.55, không có lỗi nghiêm trọng | 13 |

## Điểm Trung Bình Theo Nhóm
| Nhóm | Faithfulness | Ans.Rel | Ctx.Prec | Ctx.Rec | Avg |
|------|-------------|---------|----------|---------|-----|
| C1_retrieval_failure | 0.328 | 0.222 | 0.152 | 0.011 | 0.178 |
| C2_hallucination | 0.000 | 0.283 | 0.317 | 0.533 | 0.283 |
| C3_answer_irrelevant | 0.700 | 0.000 | 0.526 | 0.554 | 0.445 |
| OK | 0.862 | 0.838 | 0.803 | 0.800 | 0.826 |

## 10 Mẫu Điểm Thấp Nhất
| # | Câu hỏi (rút gọn) | F | AR | CP | CR | Avg | Nhóm |
|---|-------------------|---|----|----|----|----|------|
| 1 | What are the circumstances under which data can be processed... | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C1_retrieval_failure |
| 2 | What is considered a valid format for expressing the consent... | 0.00 | 0.00 | 0.27 | 0.00 | 0.07 | C1_retrieval_failure |
| 3 | How long does it take for the party to inform the data subje... | 0.00 | 0.00 | 0.27 | 0.00 | 0.07 | C1_retrieval_failure |
| 4 | What form must a request to withdraw consent be presented in... | 0.00 | 0.00 | 0.27 | 0.00 | 0.07 | C1_retrieval_failure |
| 5 | How long does the data controller have to fulfill a data sub... | 0.00 | 0.00 | 0.27 | 0.00 | 0.07 | C1_retrieval_failure |
| 6 | What is considered as transferring personal data outside Vie... | 0.50 | 0.00 | 0.00 | 0.00 | 0.12 | C1_retrieval_failure |
| 7 | Why would a data controller be required to notify a data sub... | 0.50 | 0.00 | 0.00 | 0.00 | 0.12 | C1_retrieval_failure |
| 8 | Why does the taxpayer need to declare and be responsible for... | 0.50 | 0.00 | 0.00 | 0.00 | 0.12 | C1_retrieval_failure |
| 9 | What are the requirements for obtaining consent from the dat... | 0.00 | 0.50 | 0.00 | 0.00 | 0.12 | C1_retrieval_failure |
| 10 | Must a person be informed about the potential consequences o... | 0.00 | 0.00 | 0.53 | 0.00 | 0.13 | C2_hallucination |

## Phân Tích Nguyên Nhân Gốc Rễ

### C1 -- Retrieval Failure (18 mẫu, 36%)
**Biểu hiện**: context_precision < 0.4 VÀ context_recall < 0.4.
**Nguyên nhân**: FAISS retriever trả về các chunks không chứa câu trả lời.
Xảy ra với các câu hỏi multi-context hoặc reasoning trải rộng nhiều tài liệu,
hoặc khi từ khóa trong câu hỏi không khớp với vocabulary trong chunks đã index.
**Khuyến nghị sửa**:
- Tăng `k` từ 3 lên 5 trong `vectorstore.as_retriever(search_kwargs={"k": 5})`
- Dùng hybrid search (BM25 + dense) để cải thiện keyword recall
- Thêm metadata filtering để giới hạn retrieval vào phần tài liệu liên quan

### C2 -- Hallucination / Faithfulness Failure (6 mẫu, 12%)
**Biểu hiện**: faithfulness < 0.4 dù context đã được truy xuất.
**Nguyên nhân**: LLM tạo ra thông tin không có cơ sở từ context được truy xuất,
đặc biệt khi context mơ hồ hoặc chỉ liên quan một phần.
**Khuyến nghị sửa**:
- Tăng cường system prompt: thêm chỉ thị rõ ràng "KHÔNG dùng thông tin ngoài context"
- Dùng Chain-of-Thought prompting để gắn từng luận điểm với câu cụ thể trong context
- Hậu xử lý: từ chối câu trả lời có faithfulness < 0.5 và thử lại với prompt chặt hơn

### C3 -- Answer Irrelevancy (13 mẫu, 26%)
**Biểu hiện**: answer_relevancy < 0.4 -- mô hình trả về "không tìm thấy thông tin"
thay vì câu trả lời trực tiếp.
**Nguyên nhân**: System prompt quá thận trọng, yêu cầu mô hình nói
"Không tìm thấy thông tin trong tài liệu" khi context không đủ,
dẫn đến câu trả lời không có nội dung và bị chấm 0 về relevancy.
**Khuyến nghị sửa**:
- Viết lại system prompt để mô hình cố gắng trả lời dù context không đầy đủ
- Thêm ngưỡng độ tin cậy retrieval: chỉ fallback "no info" khi tất cả chunks có cosine similarity < 0.6
- Xem xét dùng query rewriting (HyDE) để cải thiện retrieval trước khi fallback

### C4 -- Partial Failure (0 mẫu, 0%)
**Biểu hiện**: Tất cả metrics đều yếu (avg < 0.55), không có lỗi chủ đạo nào.
**Nguyên nhân**: retrieval yếu + faithfulness yếu cộng lại thành chất lượng tổng thể kém.
**Khuyến nghị sửa**: Áp dụng đồng thời fix của C1 và C2.

### Tổng Thể (37/50 mẫu lỗi, 74%)
Lỗi chủ đạo là C1 (retrieval failure) -- FAISS retriever không truy xuất được chunks liên quan.
Lỗi thứ cấp là C3 (answer irrelevancy) -- do system prompt quá thận trọng với fallback "no info".

## Thứ Tự Ưu Tiên Khuyến Nghị
1. **Tăng retrieval k** (cải thiện nhanh -- không cần retrain)
2. **Nới lỏng fallback "no info"** -- cố gắng trả lời một phần thay vì từ chối hoàn toàn
3. **Thêm BM25 hybrid retrieval** cho các câu hỏi nặng về keyword
4. **Tăng cường faithfulness prompt** để giảm hallucination khi context mơ hồ
