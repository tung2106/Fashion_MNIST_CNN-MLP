# Số liệu bổ sung cho báo cáo Nhóm 5

Các phép tính dưới đây dùng bộ trọng số đã lưu với seed 42 của lần chạy `selection_20261104_144952_e58647`. Mã chỉ đọc dữ liệu, chạy suy luận và tổng hợp dự đoán. Ba bộ trọng số được giữ nguyên.

| Mục | Tệp | Cách đọc |
|---|---|---|
| 3.2 và 4.4 | [nguon.json](nguon.json) | Mã SHA-256 của các bộ trọng số, tệp chia tập và kết quả kiểm tra ảnh trùng. Mỗi ảnh được băm trên 784 byte gốc. |
| 5.5 | [doi_chieu.csv](doi_chieu.csv) | So sánh CNNPlus với từng mô hình đối chứng trên cùng mã ảnh. `only_plus` và `only_base` là số ảnh chỉ một mô hình nhận đúng. Hiệu của hai số là `net`. |
| 5.6 | [diem_softmax.csv](diem_softmax.csv) | Nhóm ảnh theo điểm lớn nhất. Mỗi khoảng gồm cận dưới và loại cận trên, riêng khoảng cuối gồm cả 1. `mean_score` và `accuracy` nằm trong khoảng từ 0 đến 1. |
| 3.4 và 5.8 | [dac_trung.csv](dac_trung.csv) | Mỗi dòng ứng với một cách biểu diễn và một cặp lớp. Nhân `rate` với 100 để đọc theo phần trăm như Bảng 5.5. |

## Cách tính Bảng 5.5

Nhóm dùng 2.400 ảnh kiểm định thuộc bốn lớp. Ba cặp dùng chung 600 ảnh Shirt, lần lượt ghép với 600 ảnh T-shirt/top, Coat và Pullover. Mỗi cặp có 1.200 ảnh. Các cặp được chọn để tìm hiểu lỗi đã quan sát. Kết quả chỉ mô tả các mô hình đã chọn.

1. Tạo sáu vectơ cho mỗi ảnh. Ba cách trực tiếp gồm 784 mức sáng trong khoảng từ 0 đến 1, 49 giá trị trung bình của ô 4 × 4 và 98 giá trị tương phản theo hai hướng trong mỗi ô. Ba mạng dùng ảnh chuẩn hóa theo thống kê huấn luyện và trả về 128 giá trị trước tầng phân loại cuối.
2. Chuẩn hóa độ dài mỗi vectơ về 1. Tính độ tương đồng cosin bằng tích vô hướng. Lần lượt so sánh mỗi ảnh với 599 ảnh khác cùng lớp và 600 ảnh của lớp còn lại.
3. Đếm một ảnh vào `n_positive` nếu độ tương đồng trung bình trong lớp lớn hơn độ tương đồng trung bình với lớp khác. Loại chính ảnh đang xét khỏi phép tính. Trường hợp bằng nhau được ghi ở `n_equal`.
4. Chia số đạt tiêu chí cho 1.200. Ví dụ ở cặp Shirt và Coat với CNNPlus, 499 ảnh Shirt và 589 ảnh Coat đạt tiêu chí, tổng cộng 1.088/1.200, tương ứng 90,67%. Đây là phép so sánh có dùng nhãn thật trên tập kiểm định. Độ chính xác kiểm thử mười lớp của CNNPlus với seed 42 là 93,70%.

## Tính lại khi có đủ dữ liệu gốc

Chạy từ thư mục gốc dự án trong môi trường Python có các thư viện của dự án. Lệnh sẽ ghi lại ba bảng CSV và tệp JSON trong thư mục này.

```powershell
python -m reports.results.dac_trung.so_sanh_dac_trung
```

Cần bốn tệp IDX đã giải nén trong `data/raw/FashionMNIST/raw`, ba tệp trọng số trong `models/checkpoints`, tệp chia tập và dự đoán của các lần chạy `mlp`, `cnn`, `cnn_plus_aug` trong `experiments/runs/selection_20261104_144952_e58647`. Các tệp gốc dung lượng lớn có thể chỉ có trên máy lưu kết quả. Các tệp kiểm tra đi kèm gồm [danh sách mã băm dữ liệu](../20261104/data_manifest.json) và [thông tin bản đồ đặc trưng](../20261104/feature_metadata.json).

Phép so sánh theo mã ảnh kiểm tra nhãn thật với tệp nhãn gốc và đối chiếu mã băm của trọng số. Khi trích xuất vectơ 128 chiều, mã kiểm tra rằng đưa vectơ này qua tầng cuối cho cùng điểm đầu ra với khi chạy cả mạng.
