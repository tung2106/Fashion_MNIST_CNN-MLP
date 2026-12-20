# Phân loại ảnh thời trang bằng CNN

**Nhóm 5 · Học phần Trí tuệ nhân tạo · Giảng viên hướng dẫn TS. Dương Thị Hiền Thanh**

Trường Công nghệ Thông tin và Truyền thông, Đại học Công nghiệp Hà Nội

Nhóm dùng PyTorch để phân loại mỗi ảnh xám 28 × 28 pixel của Fashion-MNIST vào một trong 10 lớp. Trên cùng 10.000 ảnh kiểm thử, CNNPlus nhận đúng **9.370 ảnh (93,70%)**, nhiều hơn CNN cơ bản 159 ảnh và MLP 515 ảnh. Ứng dụng Streamlit cho phép so sánh dự đoán của cả ba mô hình trên từng ảnh.

[Báo cáo PDF · 39 trang](reports/ban_nop/Bao_cao_Nhom_5.pdf) · [Bản Word](reports/ban_nop/Bao_cao_Nhom_5.docx) · [PowerPoint · 15 slide](reports/thuyet_trinh/thuyet_trinh_fashion_mnist.pptx) · [Slide PDF](reports/thuyet_trinh/thuyet_trinh_fashion_mnist.pdf) · [Kịch bản 7 phút](demo/kich_ban_trinh_bay.md)

## Chạy demo trên Windows

1. Chọn **Code → Download ZIP** trên GitHub và giải nén, hoặc chạy lệnh dưới đây trong PowerShell.

   ```powershell
   git clone https://github.com/tung2106/Fashion_MNIST_CNN-MLP.git
   ```

2. Mở thư mục dự án trên máy và nhấp đúp **[2_Chay_demo.cmd](2_Chay_demo.cmd)**. Lần đầu cần Internet. Chương trình tự gọi trình cài đặt khi cần, tạo môi trường Python 3.12 và tải 10.000 ảnh kiểm thử cùng nhãn. Nếu thiếu Python 64-bit, chọn **C** để cài bằng WinGet.
3. Khi trình duyệt mở, kiểm tra dòng **10.000 ảnh kiểm thử · CPU**. Bạn có thể nhập ID từ 0 đến 9999. Giữ cửa sổ lệnh mở trong lúc dùng và nhấn `Ctrl+C` để dừng.

Ba [bộ trọng số](models/checkpoints/README.md) đã có trong kho mã. Sau khi cài và tải đủ dữ liệu, máy có thể chạy ngoại tuyến trên CPU. Nếu tải dữ liệu bị gián đoạn, ứng dụng có 8 ảnh mẫu dự phòng. Mở lại `2_Chay_demo.cmd` khi có mạng để tải phần còn thiếu.

Bạn chỉ cần chạy riêng [1_Cai_dat.cmd](1_Cai_dat.cmd) nếu muốn chuẩn bị máy trước buổi trình bày. Xem [hướng dẫn cài đặt và xử lý sự cố](demo/README.md#cài-trên-máy-mới).

## Thử hai ảnh áo sơ mi

Chọn một ảnh, bấm **Dự đoán** rồi **Hiện nhãn thật**. Khi đổi ảnh, ứng dụng ẩn kết quả cũ để bạn thử đoán trước.

| Ảnh | Thao tác | Điều cần quan sát |
|---|---|---|
| **#183** | Xem **So sánh**, sau đó mở [Đặc trưng](reports/figures/streamlit_dac_trung_183.png) | MLP chọn áo phông. Hai CNN nhận đúng áo sơ mi. So sánh vùng kích hoạt ở lớp tích chập 1 và 4 của CNNPlus. |
| **#565** | Mở [Che vùng](reports/figures/streamlit_565.png), chọn **Giảm nhiều nhất** | Chỉ CNN cơ bản nhận đúng ảnh gốc. Khi che ô hàng 2, cột 4, điểm áo phông của CNNPlus giảm từ 58,10% xuống 31,43% và áo sơ mi lên đầu. |

![Ứng dụng Streamlit so sánh ba dự đoán cho ảnh áo sơ mi số 183](reports/figures/streamlit_183.png)

Trong hình, CNNPlus gán điểm softmax 81,77% cho lớp áo sơ mi trên **một ảnh**. Độ chính xác 93,70% là tỷ lệ dự đoán đúng trên **toàn bộ tập kiểm thử**. Dự án chưa đánh giá ảnh chụp bằng điện thoại.

## Phương pháp và kết quả

Nhóm chia 60.000 ảnh huấn luyện gốc thành 54.000 ảnh để học và 6.000 ảnh để chọn mô hình, giữ tỷ lệ từng lớp. Tập kiểm thử gồm 10.000 ảnh riêng. Nhóm tính trung bình và độ lệch chuẩn trên tập huấn luyện. Các phép cắt ngẫu nhiên và lật ngang chỉ áp dụng khi huấn luyện những cấu hình có tăng cường dữ liệu.

- **MLP** trải ảnh thành 784 giá trị. **CNN cơ bản** dùng hai lớp tích chập để học các mẫu cục bộ. **CNNPlus** dùng bốn lớp tích chập, BatchNorm và Dropout.
- **Huấn luyện trên Google Colab GPU** với hàm mất mát Cross-Entropy, bộ tối ưu Adam và tối đa 30 vòng. Trong mỗi lượt, nhóm giữ trọng số có mất mát kiểm định thấp nhất.
- **Chọn mô hình** bằng Macro-F1 trên 6.000 ảnh kiểm định. CNNPlus có tăng cường dữ liệu đạt **94,30%**, cao nhất trong [7 cấu hình ở seed 42](reports/results/20261104/validation_comparison.csv). Macro-F1 là trung bình điểm F1 của 10 lớp, mỗi lớp có trọng số như nhau.

### Kết quả kiểm thử ở seed 42

| Mô hình | Số ảnh đúng / 10.000 | Độ chính xác | Macro-F1 |
|---|---:|---:|---:|
| MLP | 8.855 | 88,55% | 88,55% |
| CNN cơ bản | 9.211 | 92,11% | 92,09% |
| CNNPlus có tăng cường dữ liệu | **9.370** | **93,70%** | **93,66%** |

Với cùng cách chia dữ liệu, CNNPlus đạt độ chính xác trung bình **93,80%** qua ba lần huấn luyện với seed 42, 123 và 2026. Độ lệch chuẩn mẫu là 0,091 điểm phần trăm. Bản demo dùng seed 42 đã chọn trước. Xem [bảng kiểm thử](reports/results/20261104/test_comparison.csv), [đối chiếu theo từng ảnh](reports/results/dac_trung/doi_chieu.csv) và [biên bản kiểm tra trên CPU](reports/verification/20261108/bien_ban_kiem_tra.md).

### Mô hình học được gì?

- [Phân tích đặc trưng](reports/results/dac_trung/README.md) so sánh độ sáng, độ tương phản tính thủ công và 128 đặc trưng mạng tự học. Trong 1.200 ảnh kiểm định thuộc hai lớp sơ mi và áo khoác, 1.088 ảnh có đặc trưng CNNPlus gần với lớp của mình hơn theo độ tương đồng cosin trung bình.
- [Thử che vùng](reports/results/che_vung/README.md) lần lượt che từng ô 4 × 4 pixel trên 1.000 ảnh sơ mi. Có 608 ảnh đổi dự đoán ít nhất một lần trong 49 vị trí. Phép thử cho biết độ nhạy theo vị trí. Một ô làm đổi dự đoán chưa đủ để kết luận bộ phận nào của áo gây nhầm.

## Đọc mã và thực hành

| Mục đích | Tài liệu và mã nguồn |
|---|---|
| Hiểu luồng dự án | [Khái niệm cơ bản](docs/README.md) · [Cấu trúc thư mục](docs/project_structure.md) · [Notebook](notebooks/README.md) |
| Từ ảnh đầu vào đến mô hình | [Dữ liệu](data/README.md) · [Kiến trúc](models/README.md) · [Huấn luyện](training/README.md) · [Đánh giá](evaluation/README.md) |
| Chạy và kiểm tra | [Demo Streamlit](demo/README.md) · [Kiểm thử](tests/README.md) · [Lệnh hỗ trợ](scripts/README.md) · [Thực nghiệm gốc](experiments/README.md) |
| Chuẩn bị báo cáo | [Báo cáo và số liệu](reports/README.md) · [Lịch trình chiếu và demo](reports/thuyet_trinh/README.md) · [45 câu ôn vấn đáp](reports/thuyet_trinh/on_van_dap_va_demo.docx) |

Để xem ba lớp CNNPlus chấm điểm cao nhất cho một ảnh mẫu, mở PowerShell tại thư mục gốc sau khi cài đặt.

```powershell
.\.venv\Scripts\python.exe -m demo.du_doan_anh --image demo/examples/sample_183.png
```

Nếu muốn thực hiện lại thí nghiệm, dùng `.\.venv\Scripts\python.exe -m scripts.dong_goi_colab` để tạo `experiments/source.zip`. Tải tệp này lên `/content/source.zip` trên Colab, chọn GPU T4 rồi mở [notebook chọn mô hình](notebooks/05_chon_mo_hinh.ipynb). Mọi bước cập nhật trọng số chỉ chạy trên Colab GPU. [Hướng dẫn notebook](notebooks/README.md) nêu rõ các lần chạy đã lưu và phạm vi kiểm tra sau khi tổ chức lại mã.
