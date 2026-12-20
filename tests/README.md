# Kiểm tra dự án

Chạy các lệnh PowerShell sau tại thư mục gốc sau khi [cài đặt demo](../demo/README.md#cài-trên-máy-mới).

## Kiểm tra trên máy vừa tải dự án

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_tai_du_lieu_demo
.\.venv\Scripts\python.exe -m tests.kiem_tra_demo
```

- Lệnh đầu mô phỏng tải lần đầu, dùng lại tệp khi ngoại tuyến, thay tệp lỗi và xử lý tải bị gián đoạn. Kiểm thử dùng thư mục tạm và không cần mạng.
- Lệnh sau nạp ba mô hình trên CPU, thử 8 ảnh mẫu và đối chiếu 49 vị trí che ở từng ảnh minh họa. Khi có đủ tập kiểm thử, lệnh kiểm tra thêm [kết quả trên 1.000 ảnh sơ mi](../reports/results/che_vung/README.md).

## Đối chiếu với dữ liệu huấn luyện và kết quả gốc

Hai lệnh dưới cần cả dữ liệu Fashion-MNIST gốc và [thư mục kết quả thực nghiệm](../experiments/README.md). Trình cài đặt demo chỉ tải tập kiểm thử. Các lệnh này chạy trên CPU với trọng số cố định.

```powershell
.\.venv\Scripts\python.exe -m tests.kiem_tra_du_an
.\.venv\Scripts\python.exe -m tests.kiem_tra_mo_hinh --output demo/output/kiem_tra_mo_hinh.json
```

Lệnh thứ nhất kiểm tra mã, cách chia dữ liệu và các bộ trọng số. Lệnh thứ hai đối chiếu chỉ số và chạy lại 10.000 ảnh kiểm thử cho mỗi mô hình. Đường dẫn đầu ra trên giữ nguyên [biên bản kiểm tra ngày 08/11/2026](../reports/verification/20261108/bien_ban_kiem_tra.md).

## Kiểm tra huấn luyện trên Google Colab GPU

Chỉ chạy `python -m tests.kiem_tra_huan_luyen_gpu` và `python -m unittest tests.test_quy_trinh_gpu` trên Colab GPU. Các bước này kiểm tra vòng học, giảm tốc độ học, dừng sớm và nạp lại trọng số. Kết quả kiểm tra huấn luyện đã lưu thuộc phiên trước khi tổ chức lại thư mục.
