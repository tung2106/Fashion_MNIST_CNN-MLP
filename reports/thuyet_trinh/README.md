# Thuyết trình và ôn vấn đáp

- [PowerPoint 15 slide](thuyet_trinh_fashion_mnist.pptx) có ghi chú lời dẫn, các mốc thời gian và nguồn minh họa.
- [PDF dự phòng](thuyet_trinh_fashion_mnist.pdf) có cùng 15 slide.
- [Ôn vấn đáp và demo](on_van_dap_va_demo.docx) gồm 45 câu hỏi dự kiến. Trang 9 hướng dẫn thao tác. Trang 11 có bảng chia thời gian.

## Hai cách trình bày trong 7 phút

- **Chỉ dùng PowerPoint.** Ghi chú của 15 slide có trọn lời thuyết trình. Slide 13 dùng ảnh chụp kết quả đã lưu.
- **Báo cáo kèm demo.** Dùng lịch bên dưới để quay video. Mở [Streamlit](../../demo/README.md) trước khi ghi hình. Sau slide 12 chuyển sang web, rồi trở về PowerPoint để trình chiếu slide 13.

| Thời gian | Màn hình | Nội dung |
|---|---|---|
| 0:00–0:21 | Slide 1–2 | Giới thiệu đề tài và sáu chương báo cáo |
| 0:21–1:00 | Slide 3–4 | Nêu đầu vào, đầu ra, cách chia và chuẩn hóa dữ liệu |
| 1:00–1:30 | Slide 5 | So sánh MLP và CNN qua phép tính tích chập |
| 1:30–2:00 | Slide 6 | Từ hai lên bốn lớp tích chập, hai bản đồ kích hoạt trên ảnh 183 |
| 2:00–2:35 | Slide 7 | Giải thích Cross-Entropy, lan truyền ngược, Adam và cách giữ trọng số |
| 2:35–3:05 | Slide 8 | Chọn cấu hình bằng Macro-F1 trên 6.000 ảnh kiểm định |
| 3:05–3:25 | Slide 9 | Độ chính xác trên 10.000 ảnh kiểm thử và chênh lệch theo từng ảnh |
| 3:25–3:55 | Slide 10 | Hai ô có cùng mức sáng nhưng khác hướng biên. Tính 98 giá trị tương phản |
| 3:55–4:30 | Slide 11 | Đối chiếu điểm ảnh, tương phản thủ công và đặc trưng tự học trên hai cặp áo |
| 4:30–4:40 | Slide 12 | Giới thiệu ảnh 183 và 565, giữ ẩn nhãn |
| 4:40–6:20 | Trình duyệt | [Thao tác trên web](../../demo/kich_ban_trinh_bay.md), mở đặc trưng và thử che vùng |
| 6:20–7:00 | Slide 13–15 | Đối chiếu hai kết quả, phân tích nhầm lẫn, nêu hướng phát triển và cảm ơn cô |

## Đối chiếu số liệu

- [Bảy cấu hình ở seed 42](../results/20261104/validation_comparison.csv) được so sánh bằng Macro-F1 kiểm định. Với mỗi cấu hình, nhóm giữ vòng có mức mất mát kiểm định thấp nhất. [Đường học CNNPlus](../results/20261104/CNNPlus_history.csv) gồm 30 vòng.
- [Kết quả kiểm thử](../results/20261104/test_comparison.csv) cho thấy CNNPlus nhận đúng 9.370 ảnh ở seed 42. Ba lần dùng seed 42, 123 và 2026 cho độ chính xác trung bình 93,80%.
- [Phép đo đặc trưng](../results/dac_trung/README.md) đối chiếu trung bình độ tương đồng cosin trên từng cặp lớp. Cột 91% ở slide 11 làm tròn từ 1.088/1.200 ảnh kiểm định của cặp sơ mi và áo khoác. Xem thêm Bảng 5.5 trong [báo cáo](../ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf).
- [Phép che vùng](../results/che_vung/README.md) khảo sát độ nhạy trên 1.000 ảnh sơ mi. Ở ảnh 565, hai điểm 58,10% và 31,43% đều thuộc lớp áo phông.
