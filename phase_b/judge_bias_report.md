# Báo Cáo Phân Tích Độ Lệch (Bias) của LLM-as-Judge

## Tổng Quan

Báo cáo này phân tích các độ lệch tiềm năng của LLM judge (meta/llama-3.1-8b-instruct) dựa trên 20 lần so sánh pairwise và 20 mẫu được chấm điểm tuyệt đối.

## 1. Position Bias (Thiên Lệch Vị Trí)

Vị trí A (RAG) thắng: **9/20** (45.0%)
Vị trí B (Baseline) thắng: **11/20** (55.0%)
Hòa: **0/20** (0.0%)
Điểm position bias: **-0.100** (0=trung lập, dương=thiên về A)

> Position bias nằm trong ngưỡng chấp nhận được (chênh lệch < 20%).

## 2. Length Bias (Thiên Lệch Độ Dài)

Khi câu trả lời RAG dài hơn: RAG thắng 1/1 (100.0%)
Khi câu trả lời RAG ngắn hơn: RAG thắng 8/19 (42.1%)

> **CẢNH BÁO**: Phát hiện length bias. Judge có xu hướng ưu tiên câu trả lời dài hơn bất kể chất lượng. Cách giảm thiểu: chuẩn hóa độ dài câu trả lời trước khi so sánh.

## 3. Score Inflation (Phồng Điểm trong Absolute Scoring)

Điểm tuyệt đối trung bình: **3.33/5.0**
- correctness (độ chính xác): 3.90/5
- completeness (độ đầy đủ): 3.10/5
- groundedness (độ bám context): 3.00/5

> Phân bố điểm được hiệu chỉnh tốt (trung bình <= 3.5/5).

## 4. Mức Độ Đồng Thuận Giữa Các Người Chấm (Inter-Annotator Agreement)

Cohen's Kappa: **0.643**
Mức độ đồng thuận: substantial -- đáng kể (0.6-0.8)

Phân bố nhãn của Annotator 1 (chuyên gia nghiêm khắc):
- Nhãn 1 (Kém): 6
- Nhãn 2 (Chấp nhận được): 8
- Nhãn 3 (Tốt): 1

Phân bố nhãn của Annotator 2 (người dùng dễ tính):
- Nhãn 1 (Kém): 7
- Nhãn 2 (Chấp nhận được): 7
- Nhãn 3 (Tốt): 1

> Mức độ đồng thuận giữa các người chấm ở mức chấp nhận được (kappa >= 0.4).

## 5. Verbosity / Vocabulary Bias (Thiên Lệch Ngôn Từ)

Mô hình judge (llama-3.1-8b-instruct) có các xu hướng đã biết sau:
- Ưu tiên câu trả lời có chuỗi lập luận rõ ràng hơn là câu trả lời ngắn gọn theo dữ kiện
- Có thể đánh giá không chính xác khi câu trả lời bằng tiếng Việt so với tiếng Anh
- Có recency bias: xu hướng đánh giá cao câu trả lời được trình bày sau trong prompt dài
- Khả năng phát hiện lỗi dữ kiện tinh tế trong nội dung chuyên ngành còn hạn chế

## 6. Khuyến Nghị

| Loại Bias | Mức Độ | Cách Giảm Thiểu |
|-----------|--------|----------------|
| Position bias | Thấp | Đổi chỗ A/B và lấy trung bình cả hai chiều |
| Length bias | Trung bình | Cắt ngắn câu trả lời về cùng độ dài tối đa trước khi chấm |
| Score inflation | Thấp | Thêm ví dụ hiệu chỉnh vào system prompt |
| Bất đồng giữa người chấm | Thấp | Dùng majority vote từ 3 lần gọi judge độc lập |
| Domain bias | Chưa xác định | Kiểm tra thủ công với chuyên gia trong lĩnh vực |
