# Thuyết trình và ôn vấn đáp

- [PowerPoint 10 slide](thuyet_trinh_fashion_mnist.pptx) có ghi chú lời dẫn, các mốc thời gian và nguồn minh họa.
- [PDF dự phòng](thuyet_trinh_fashion_mnist.pdf) có cùng 10 slide.
- [Ôn vấn đáp và demo](on_van_dap_va_demo.docx) gồm 45 câu hỏi dự kiến. Trang 9 hướng dẫn thao tác. Trang 11 có bảng chia thời gian.

## Trình tự quay 6 phút 20 giây

| Thời gian | Màn hình | Nội dung |
|---|---|---|
| 0:00–0:50 | Slide 1–2 | Bài toán, đầu vào 28 × 28 và một nhãn trong 10 lớp |
| 0:50–2:15 | Slide 3–4 | Đọc ba cột theo đơn vị nghìn ảnh, so sánh MLP và CNN, xem kênh 0 trên ảnh 183 |
| 2:15–3:35 | Slide 5–6 | Phân biệt độ chính xác kiểm thử và tỷ lệ ảnh gần lớp mình hơn trên hai cặp áo |
| 3:35–4:05 | Slide 7 | Đọc biểu đồ 227 ảnh sơ mi bị phân loại sai. Chỉ cột vàng gồm 94 ảnh nhầm thành áo phông, nêu hướng phát triển |
| 4:05–4:15 | Slide 8 | Giới thiệu ảnh 183 và 565, chưa tiết lộ nhãn |
| 4:15–5:55 | Trình duyệt | Nhấn Alt + Tab sang web Streamlit và [thao tác trực tiếp](../../demo/kich_ban_trinh_bay.md) với ảnh 183 và 565 |
| 5:55–6:20 | Slide 9–10 | Đối chiếu hai kết quả, nêu giới hạn của phép che và cảm ơn cô |

Mở [ứng dụng](../../demo/README.md) trước khi ghi hình. Nếu cần dùng ảnh chụp ở slide 9, hãy nói rõ đây là kết quả đã lưu.

## Đối chiếu số liệu

- [Báo cáo](../ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf) trình bày cách đo ở trang 16, Bảng 5.5 ở trang 28 và giao diện ở trang 29–30.
- [Phép đo đặc trưng](../results/dac_trung/README.md) dùng nhãn thật trên từng cặp lớp. [Độ chính xác kiểm thử](../results/20261104/test_comparison.csv) của CNNPlus seed 42 là 93,70% trên 10.000 ảnh gốc.
- [Phép che vùng](../results/che_vung/README.md) khảo sát độ nhạy trên 1.000 ảnh sơ mi. Ở ảnh 565, hai điểm 58,10% và 31,43% đều thuộc lớp áo phông.
