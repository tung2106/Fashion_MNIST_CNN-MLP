# Thuyết trình và ôn vấn đáp

- [PowerPoint có lời dẫn](thuyet_trinh_fashion_mnist.pptx) gồm 14 slide chính và 4 slide dự phòng. Mở phần ghi chú để xem lời dẫn và nguồn của mỗi slide.
- [PDF dự phòng](thuyet_trinh_fashion_mnist.pdf) dùng khi không mở được PowerPoint.
- [Tài liệu Word ôn vấn đáp](on_van_dap_va_demo.docx) gồm 45 câu hỏi dự kiến, câu trả lời và kịch bản demo trong 11 trang.

Trình bày slide 1–14 trong khoảng 9 phút 30 giây, gồm 2 phút minh họa trên Streamlit. Xem bảng thời gian ở trang 11 của tài liệu ôn.

| Slide | Nội dung cần giải thích | Câu ôn |
|---|---|---|
| 1–5 | Dữ liệu, kiểm tra ảnh trùng, so sánh MLP và CNN, vai trò của gradient và Adam | 1–18 |
| 6–8 | Cách chọn cấu hình, độ chính xác, Precision và Recall của lớp sơ mi | 19–24, 33–35, 37–39 |
| 9–11 | Bản đồ đặc trưng, hai ô có cùng độ sáng trung bình, phép đo trên 2.400 ảnh kiểm định | 25–32, 40 |
| 12–14 | Hai ảnh sơ mi, tác động của che vùng và giới hạn khi dùng ảnh thực tế | 41–45 |
| 15–18 | Softmax, đường học, ví dụ tích chập và cách tính chênh lệch 159 ảnh | 10, 20–22, 35–38 |

## Demo

Mở [ứng dụng Streamlit](../../demo/README.md) trước khi trình bày. Chọn ảnh 183, bấm **Dự đoán** rồi **Hiện nhãn thật**. Lặp lại với ảnh 565, mở **Che vùng** và chọn hàng 2, cột 4. Nếu dùng ảnh chụp ở slide 12–13 thay cho thao tác trực tiếp, hãy nói rõ đây là kết quả đã lưu.

## Đối chiếu số liệu

[Báo cáo đã hiệu đính](../ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf) trình bày cách đo ở trang 16 và Bảng 5.5 ở trang 28. Kết quả [so sánh đặc trưng](../results/dac_trung/README.md) dùng nhãn thật ở từng cặp lớp. Độ chính xác [kiểm thử mười lớp](../results/20261104/test_comparison.csv) của bản demo seed 42 là 93,70%. [Phép che vùng](../results/che_vung/README.md) khảo sát độ nhạy trên 1.000 ảnh sơ mi.
