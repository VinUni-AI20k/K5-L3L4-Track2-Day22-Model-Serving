# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm **Mây Xanh** (hung309911) · Ryzen 7 4800H, RAM khả dụng 15,42 GiB, GeForce GTX 1650 4 GiB

Model **Qwen3-0.6B** (tier smoke) · Engine dự kiến **llama.cpp b12977**

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

[điền: bytes/token của ba config, công thức đã dùng, và so sánh với số llama-server báo ở cùng -c. Lệch bao nhiêu, vì sao.]

## 2 · Thứ tự prompt

Dự đoán trước khi chạy. A giữ khối hệ thống và schema ở đầu nên sẽ tái dùng phần lớn token và giảm TTFT. B đổi giờ gần đầu nên sẽ phải tính lại gần trọn prompt. Với B, reuse 256 có thể dịch KV của đoạn khớp đã lưu, nhưng mình dự đoán nó khó khôi phục cả khối cố định khi vị trí sai khác đầu tiên vẫn chứa token mới của lượt hiện tại.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO định trước khi chạy gồm p95 TTFT ≤ 2,0 s và p95 của ITL trung bình theo từng request ≤ 100 ms. Knee là mức tải cao nhất trong dãy liên tiếp từ thấp lên còn đạt cả hai ngưỡng, không lỗi và hàng chờ ổn định.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
