# Báo cáo và thuyết trình của Nhóm 5

**Phân loại ảnh thời trang bằng CNN** · Học phần Trí tuệ nhân tạo

Giảng viên hướng dẫn **TS. Dương Thị Hiền Thanh**

Trường Công nghệ Thông tin và Truyền thông, Đại học Công nghiệp Hà Nội

## Tài liệu nộp và trình bày

| Tài liệu | Mở tệp |
|---|---|
| Báo cáo gồm 6 chương | [PDF · 39 trang](ban_nop/Bao_cao_Nhom_5.pdf) · [Word](ban_nop/Bao_cao_Nhom_5.docx) |
| Bài thuyết trình | [PowerPoint · 15 slide có ghi chú](thuyet_trinh/thuyet_trinh_fashion_mnist.pptx) · [PDF dự phòng](thuyet_trinh/thuyet_trinh_fashion_mnist.pdf) |
| Báo cáo kèm demo trong 7 phút | [Lịch trình theo slide](thuyet_trinh/README.md) · [Kịch bản và thao tác trên Streamlit](../demo/kich_ban_trinh_bay.md) |
| Ôn tập | [45 câu hỏi vấn đáp và hướng dẫn demo](thuyet_trinh/on_van_dap_va_demo.docx) |
| Thông tin nhóm | [Thành viên, mã sinh viên và giảng viên](thong_tin_nhom.json) |

Khi quay video, sau slide 12 chuyển sang [ứng dụng Streamlit](../demo/README.md) lúc **4:40**. Dùng ảnh **#183** để xem đặc trưng và **#565** để thử che vùng. Lúc **6:20**, quay về slide 13 để đối chiếu kết quả và kết luận.

## Tra cứu nội dung và số liệu

Số trang dưới đây là số in ở chân trang. Bìa không đánh số. Phần đầu dùng số La Mã i–v. Chương 1 bắt đầu từ trang 1.

| Nội dung | Bằng chứng trong dự án |
|---|---|
| So sánh MLP và CNN, trang 4–5 | [Sơ đồ hai mô hình](figures/mlp_va_cnn_xu_ly_anh.png) · [Kiến trúc CNNPlus](figures/kien_truc_cnnplus.png) |
| Dữ liệu và thiết kế đặc trưng, trang 14–16 | [Tiền xử lý và tăng cường dữ liệu](figures/tien_xu_ly_va_augmentation.png) · [Kiểm tra trùng ảnh](results/dac_trung/nguon.json) |
| Chọn cấu hình và đánh giá, chương 5 | [Bảng kiểm định](results/20261104/validation_comparison.csv) · [Bảng kiểm thử](results/20261104/test_comparison.csv) · [Kết quả thí nghiệm ban đầu](results/20261104/bao_cao_danh_gia.md) |
| Phân tích lỗi và đặc trưng, mục 5.5–5.8 | [Đối chiếu từng ảnh, điểm softmax và cách tính Bảng 5.5](results/dac_trung/README.md) |
| Che vùng và giao diện, mục 5.9–5.10 | [Phép đo trên 1.000 ảnh sơ mi](results/che_vung/README.md) · [Ảnh #183](figures/streamlit_183.png) · [Ảnh #565](figures/streamlit_565.png) |

[Biên bản kiểm tra trên CPU](verification/20261108/bien_ban_kiem_tra.md) đối chiếu 30.000 dự đoán với kết quả Colab. Kho mã có [ba bộ trọng số để demo](../models/checkpoints/README.md). Các tệp chia dữ liệu, nhật ký và ZIP của từng lần huấn luyện được lưu riêng theo [hướng dẫn thực nghiệm](../experiments/README.md).
