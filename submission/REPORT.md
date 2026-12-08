# LAB 22 · Đo hiệu năng phục vụ Trợ lý Vận hành

Nhóm **Mây Xanh** (hung309911) · Ryzen 7 4800H, RAM hệ thống 15,42 GiB, GeForce GTX 1650 4 GiB

Đo ngày **08/12/2026, UTC+7** trên Windows 11, trong container Ubuntu 24.04 chạy qua Docker Desktop và WSL2. Container thấy 16 luồng logic và 7,47 GiB RAM. Engine **llama.cpp b12977** (commit `1579b0254`) chạy CPU, với 8 luồng inference và 8 luồng batch trong log server. Script chạy bằng Python 3.12.3.

Model **Qwen3-0.6B** (tier smoke) cho phép tự tính base logits BF16 trên máy này. Hai tệp Q4_K_M và Q8_0 đều được tạo từ cùng một tệp BF16 đã kiểm SHA‑256.

## Khuyến nghị

Chọn **llama.cpp b12977** với **Qwen3-0.6B-Q8_0** cho lượt thử tiếp theo. Q8_0 qua hai cửa gate đã đo, đạt 22/30 câu tiếng Việt và KLD trung bình 0,001426. Với workload LogiX, đặt khối hệ thống và schema công cụ ở đầu prompt để tái dùng KV. Việc chọn số slot và mức tải dưới SLO cần một lượt sweep hoàn chỉnh.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf` | `results/quant.json` |
| Số slot (-np) | Chưa xác định | Sweep dừng giữa chừng |
| Knee dưới SLO (req/s) | Chưa xác định | Sweep dừng giữa chừng |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2,0 s · ITL p95 ≤ 100 ms | Commit `b5e4170` |

## 1 · KV calculator

Với attention chuẩn, dung lượng mỗi token là `2 × số lớp × số KV head × head_dim × byte mỗi phần tử`. Hệ số 2 đếm cả K và V. f16 dùng 2 byte mỗi phần tử. Dung lượng tính bằng MiB là `byte/token × số token / 2^20`.

| Config | Số lớp | KV head | Head dim | Byte/token f16 | MiB ở 4.096 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Với Qwen3-0.6B-Q4_K_M, `-c 4096 -np 1 -ctk f16 -ctv f16`, log cấp phát thật ghi 224 MiB cho K và 224 MiB cho V. Tổng 448 MiB khớp phép tính với sai lệch **0,00%**. Dòng buffer 0 MiB xuất hiện trong lượt ước lượng bộ nhớ trước khi cấp phát. Công thức dùng các KV head của GQA và áp dụng cho các config attention chuẩn trong bảng. Bộ tính từ chối config hybrid và MLA.

## 2 · Thứ tự prompt

Dự đoán trước khi chạy. A giữ khối hệ thống và schema ở đầu nên sẽ tái dùng phần lớn token và giảm TTFT. B đổi giờ gần đầu nên sẽ phải tính lại gần trọn prompt. Với B, reuse 256 có thể dịch KV của đoạn khớp đã lưu, nhưng mình dự đoán nó khó khôi phục cả khối cố định khi vị trí sai khác đầu tiên vẫn chứa token mới của lượt hiện tại.

Dùng Q4_K_M với `-np 1 -c 8192`, một lượt làm nóng và 20 lượt đo cho mỗi biến thể. Các biến thể dùng cùng câu hỏi và giờ theo từng lượt, giới hạn 8 token đầu ra.

| Bố cục | TTFT trung vị (s) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|
| A · reuse 0 | 1,68 | 42,5 | 2.990 |
| B · reuse 0 | 17,25 | 3.018,5 | 14 |
| B · reuse 256 | 14,57 | 3.018,5 | 14 |

A giảm TTFT khoảng 90,3% so với B · reuse 0. Hai biến thể B có cùng trung vị `cache_n` và `prompt_n`, nên chênh lệch TTFT giữa chúng chưa cho thấy lợi ích cache từ reuse 256. Trong b12977, vòng dò có thể lướt qua token cũ trong cache, còn vị trí đọc prompt mới chỉ tiến khi tìm được một đoạn khớp. Token giờ mới ở vị trí sai khác đầu tiên chặn việc khớp khối cố định phía sau. [Vòng lặp reuse trong llama.cpp b12977](https://github.com/ggml-org/llama.cpp/blob/b12977/tools/server/server-context.cpp#L4134-L4184)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Commit `b5e4170` ghi gate trước khi đo. Cửa phân phối yêu cầu KLD trung bình ≤ 0,05 và top‑1 trùng BF16 ≥ 90%. Cửa tác vụ tiếng Việt cho phép giảm tối đa 5 điểm phần trăm so với Q8_0, tương đương tối đa một câu đúng trong bộ 30 câu.

Dùng cùng 8 chunk × 512 token từ `data/logix/kld_text.txt` để tính KLD với logits gốc BF16. Điểm tác vụ là số đáp án đúng trên 30 câu LogiX, lấy đáp án theo bộ quy tắc của lab, với `temperature=0` và `seed=0`. Cả hai phép đo tốc độ đều chạy 5 lần, báo trung bình ± độ lệch chuẩn.

| Model | GiB | pp512 (token/s) | tg128 (token/s) | KLD TB | Top‑1 trùng (%) | PPL/PPL BF16 | Tiếng Việt | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0,369 | 343,2 ± 11,8 | 43,3 ± 6,4 | 0,059379 | 84,951 | 1,070053 | 16/30 (53,3%) | Trượt cửa 1 và 3 |
| Qwen3-0.6B-Q8_0 | 0,596 | 230,0 ± 20,8 | 36,6 ± 2,7 | 0,001426 | 97,549 | 0,999131 | 22/30 (73,3%) | Qua cửa 1 và 3 |

Q4_K_M nhanh hơn Q8_0 khoảng **18,3%** ở decode và **49,3%** ở prefill trong `llama-bench` trên CPU này. Kích thước trọng số và đường tính của kernel CPU cùng thay đổi theo bản quant, nên phép đo chưa quy riêng mức tăng prefill cho băng thông bộ nhớ. Q4_K_M kém Q8_0 6 câu, tức 20 điểm phần trăm, nên dùng Q8_0 cho sweep. Cửa context dài là phần tùy chọn và chưa đo.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO định trước khi chạy gồm p95 TTFT ≤ 2,0 s và p95 của ITL trung bình theo từng request ≤ 100 ms. Knee là mức tải cao nhất trong dãy liên tiếp từ thấp lên còn đạt cả hai ngưỡng, không lỗi và hàng chờ ổn định.

Để kịp nộp, vòng sweep cuối dùng bố cục A, `-np 1 2` và `-c 4096 × số slot`. Mỗi cấu hình có hai lượt warm-up song song trên mọi slot. Mỗi mức tải gửi 5 request với nhịp đến Poisson, dùng cùng seed 22 và co giãn chuỗi đến để khớp rate yêu cầu. Request được gửi theo lịch riêng dù request trước còn chạy. Mỗi request yêu cầu 32 token với `ignore_eos` và có timeout 16 giây.

TTFT và ITL được đo từ sự kiện stream tại client. Goodput là số request đạt hai ngưỡng độ trễ riêng lẻ chia cho thời gian đo, tính cả lúc chờ các request cuối hoàn tất. Cờ ổn định của lab dùng tỷ lệ hoàn tất so với rate yêu cầu có bù phần thời gian xử lý cuối đợt.

Vòng đo dừng trước khi script hoàn tất và xuất `results/sweep.json` cùng biểu đồ. Dữ liệu hiện có chưa đủ để kết luận về knee, goodput tại knee hoặc đánh đổi khi tăng số slot.

## Giới hạn

- Đây là kết quả của Qwen3-0.6B trên CPU trong WSL2. Tốc độ và knee phụ thuộc vào model, tài nguyên container và tải nền của Windows.
- Cửa phân phối chỉ dùng 8 chunk của một văn bản. Q8_0 qua gate tương đối nhưng vẫn sai 8/30 câu, gồm cả 3 câu kiểm tra quá tải. Khi đánh giá khả năng triển khai thật cần mở rộng tập tác vụ và chạy kiểm tra context dài.
- Cấu hình sweep rút gọn dùng 5 request mỗi điểm tải và một seed. Với cỡ mẫu này, p95 TTFT là giá trị lớn nhất trong số request hoàn tất và nhạy với cụm request đến gần nhau. Timeout được tính là lỗi và khiến mức tải trượt.

## Cách chạy lại

Dùng bản Linux x86_64 của llama.cpp b12977 trong Ubuntu 24.04. Đặt `LLAMA_BIN_DIR` trỏ đến thư mục chứa các binary và chạy từ gốc repo. Trong lượt đo, tệp BF16 tải qua URL trong `tools/get_models.py` và SHA‑256 khớp manifest của script. [Bản phát hành llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)

```bash
python3 tools/get_models.py --tier smoke
python3 steps/1_kv.py --model models/Qwen3-0.6B-Q4_K_M.gguf --config data/configs/Qwen3-0.6B.json
python3 steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf \
  --base-model models/Qwen3-0.6B-BF16.gguf --repeats 5
python3 steps/2_prompt_order.py --model models/Qwen3-0.6B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256
python3 steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 \
  --rates 0.25 0.4 0.6 0.9 --n 5 --n-predict 32 --seed 22 --slo-ttft 2 --slo-itl 0.1 --timeout 16
python3 verify.py
```
