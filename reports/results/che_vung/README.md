# Độ nhạy khi che vùng trên ảnh Shirt

Phân tích ngày 17/12/2026 dùng checkpoint `cnn_plus_aug` seed 42 từ run `selection_20261104_144952_e58647`. [Kết quả](shirt.json) ghi mã SHA-256 của checkpoint, thứ tự lớp, thống kê và ma trận thay đổi điểm của ba ví dụ. Dự đoán ban đầu của mỗi ảnh dùng trọng số đã lưu. Không điều chỉnh ngưỡng, chọn lại cấu hình hoặc huấn luyện.

## Cách đo

1. Lấy toàn bộ 1.000 ảnh có nhãn thật Shirt từ tập test đã kiểm tra mã SHA-256. Chia ảnh 28×28 thành 49 ô kích thước 4×4.
2. Với mỗi vị trí, tạo một bản sao riêng, đặt 16 pixel của ô đó về 0 trước chuẩn hóa. Giá trị tương ứng sau chuẩn hóa là `-mean/std`. Hàng và cột trên giao diện bắt đầu từ 1.
3. Cố định lớp có điểm cao nhất của ảnh gốc. `drop_pp` bằng 100 lần hiệu điểm softmax của lớp đó trên ảnh gốc trừ điểm sau che. Màu xanh chỉ biểu diễn phần giảm, đổi vị trí để xem cả trường hợp tăng. `row_col_1based` là vị trí cho điểm sau che thấp nhất.
4. Tính một lần đổi nếu lớp đứng đầu sau che khác lớp đứng đầu ban đầu. Số lượt đổi và số ảnh đổi ít nhất một lần có mẫu số khác nhau.

| Dự đoán ban đầu | Số ảnh | Ảnh đổi ít nhất một lần | Lượt đổi / lượt che |
|---|---:|---:|---:|
| Shirt | 773 | 431 | 3.228 / 37.877 |
| T-shirt/top | 94 | 61 | 428 / 4.606 |
| Lớp khác | 133 | 116 | 878 / 6.517 |
| **Tổng** | **1.000** | **608** | **4.534 / 49.000** |

Ảnh 183 và 565 cùng có nhãn thật Shirt. Ảnh 565 là ID nhỏ nhất trong tập Shirt bị CNNPlus nhầm thành T-shirt/top. Trong 49 vị trí che, ảnh 183 giữ nguyên lớp còn ảnh 565 đổi lớp 15 lần. Ảnh 2914 thuộc lớp Sneaker và chỉ dùng minh họa, không cộng vào thống kê Shirt.

Độ nhạy phụ thuộc vào vị trí, kích thước và màu ô che. Ô đen có thể tạo cạnh mới. Kết quả không xác định một bộ phận cụ thể gây lỗi. Các lượt che có chung ảnh gốc nên không coi là 49.000 ảnh test độc lập. Accuracy 93,70% vẫn tính trên 10.000 ảnh test gốc.

## Kiểm tra trên CPU

Từ thư mục gốc, với Python trong môi trường dự án, chạy `python -m tests.kiem_tra_demo` để kiểm tra các ảnh mẫu, đối chiếu 49 ô bằng cách che trực tiếp trước chuẩn hóa và kiểm tra lại số liệu tổng hợp nếu có tập test. Chạy `python -m evaluation.che_vung` khi cần tạo lại `shirt.json` với đúng hai tệp test IDX. Cả hai dùng chế độ suy luận.

[Báo cáo](../../ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf) trình bày phép thử ở mục 5.9 và [giao diện Streamlit](../../../demo/README.md) ở mục 5.10.
