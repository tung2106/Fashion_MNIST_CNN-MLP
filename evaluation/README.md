# Đánh giá và phân tích

- `danh_gia_mo_hinh.py`: nạp checkpoint đã chốt, lưu predictions, accuracy/macro-F1, report và confusion matrix.
- `ve_bieu_do.py`: ảnh, đường học, ma trận, feature maps.
- `phan_tich_ket_qua.py` đối chiếu tập huấn luyện không tăng cường với tập kiểm định, tìm cặp lớp dễ nhầm và hiển thị kích hoạt qua các tầng.
- [che_vung.py](che_vung.py) đo thay đổi dự đoán của CNNPlus khi lần lượt che từng ô 4 × 4 pixel. Xem [kết quả trên 1.000 ảnh sơ mi](../reports/results/che_vung/README.md).

## Xem kết quả đã lưu

Xem [bảng kiểm thử](../reports/results/20261104/test_comparison.csv), [phân tích đặc trưng](../reports/results/dac_trung/README.md) hoặc [báo cáo cuối](../reports/ban_nop/Bao_cao_Nhom_5.pdf). [Báo cáo thực nghiệm ngày 04/11/2026](../reports/results/20261104/bao_cao_danh_gia.md) ghi lại thời điểm trước khi nhóm hoàn thiện giao diện Streamlit.

## Chạy lại phân tích

Lệnh dưới đây cần dữ liệu gốc và thư mục kết quả đầy đủ. Chạy từ gốc dự án trên bản sao của lần thực nghiệm vì chương trình sẽ ghi thư mục `analysis/` và tạo lại tệp ZIP.

```bash
python -m evaluation.phan_tich_ket_qua --run experiments/runs/ban_sao_thuc_nghiem
```

Thay `ban_sao_thuc_nghiem` bằng tên thư mục bản sao. Lệnh chỉ chạy suy luận và có thể mất thời gian khi tính lại nhiều dự đoán.

Bản đồ đặc trưng cho thấy mức kích hoạt. Chỉ từ màu trên bản đồ, ta chưa thể kết luận một kênh nhận diện cổ áo. Điểm softmax chưa được hiệu chuẩn. Nhóm đã xem tập kiểm thử trong bài thực hành ban đầu và dùng tập kiểm định để chọn cấu hình trong lần so sánh chính.
