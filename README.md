# Phân loại ảnh thời trang bằng CNN trên Fashion-MNIST

Dự án học sâu phân loại ảnh xám 28×28 thành 10 lớp. CNN là mô hình chính; MLP làm đối chứng. Mã được tổ chức theo chức năng, dùng chung cho huấn luyện, đánh giá và demo.

## Chạy ngay sau khi clone trên Windows

Tải toàn bộ dự án bằng **Code → Download ZIP** rồi giải nén, hoặc dùng Git.

```powershell
git clone https://github.com/tung2106/Fashion_MNIST_CNN-MLP.git
```

Mở thư mục vừa tải và nhấp đúp **[2_Chay_demo.cmd](2_Chay_demo.cmd)**. Lần đầu cần Internet để cài thư viện và tải **10.000 ảnh kiểm thử cùng nhãn**. Mở giao diện và kiểm tra dòng **10.000 ảnh kiểm thử · CPU**. Có thể chọn ID từ **0 đến 9999**.

| Tệp ở thư mục gốc | Khi nào dùng |
|---|---|
| [1_Cai_dat.cmd](1_Cai_dat.cmd) | Cài trước buổi trình bày, tải tập kiểm thử và thử ba mô hình. Nếu thiếu Python 3.12 64-bit, tệp sẽ hỏi trước khi cài bằng WinGet. |
| [2_Chay_demo.cmd](2_Chay_demo.cmd) | Tự gọi cài đặt nếu cần, kiểm tra dữ liệu và mở Streamlit. Giữ cửa sổ lệnh mở, nhấn Ctrl+C để dừng. |

Sau lần tải thành công, demo chạy ngoại tuyến trên CPU. Nếu tải tập kiểm thử bị gián đoạn, giao diện dùng 8 ảnh mẫu dự phòng. Đóng demo và mở lại khi có mạng để tự tải phần còn thiếu. Xem [chi tiết dữ liệu](demo/README.md#dữ-liệu-khi-đổi-máy) và [hướng dẫn cài đặt](demo/README.md#cài-trên-máy-mới).

## Cấu trúc dự án

| Thư mục | Có gì? | Mở khi cần |
|---|---|---|
| [models](models/README.md) | Kiến trúc MLP/CNN, nạp mô hình, checkpoint đã chọn | Xem mô hình, dùng trọng số cho demo |
| [data](data/README.md) | Dữ liệu gốc, chia tập, chuẩn hóa, augmentation | Hiểu đầu vào của mô hình |
| [training](training/README.md) | Vòng học, cấu hình, lựa chọn mô hình | Train trên Colab GPU |
| [evaluation](evaluation/README.md) | Tính chỉ số, đường học, ma trận nhầm và đặc trưng | Phân tích chất lượng/lỗi |
| [demo](demo/README.md) | Giao diện Streamlit và lệnh tạo hình offline | Trình bày demo |
| [reports](reports/README.md) | Báo cáo, bảng và hình đã kiểm chứng | Viết báo cáo, slide |
| [notebooks](notebooks/README.md) | Notebook học tập và chạy Colab | Thực hành từng bước |
| [docs](docs/README.md) | Kiến thức nền, hướng dẫn, nguồn tham khảo | Tra cứu |
| [experiments](experiments/README.md) | Các lần chạy gốc, log, ZIP và source snapshot | Truy vết số liệu |
| `scripts/`, `tests/`, `utils/` | Lệnh hỗ trợ, kiểm tra và đường dẫn chung | Bảo trì dự án |
| `archive/` | Bản cũ giữ trên máy để đối chiếu | Xem lịch sử, không chạy như mã hiện hành |

## Trình bày bằng Streamlit

Sau khi cài đặt, có thể dùng [2_Chay_demo.cmd](2_Chay_demo.cmd) hoặc chạy lệnh sau tại thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m streamlit run demo/giao_dien.py
```

Chọn **Ảnh #183**, bấm **Dự đoán** rồi **Hiện nhãn thật** để đối chiếu ba cột. Mở **Đặc trưng** để xem ảnh gốc và hai bản đồ của CNNPlus. Với **Ảnh #565**, dự đoán lại, mở nhãn rồi chọn **Che vùng** và **Giảm nhiều nhất**. Ứng dụng dùng 10.000 ảnh kiểm thử hoặc 8 ảnh mẫu khi thiếu bộ dữ liệu. Xem [hướng dẫn](demo/README.md) và [slide trình bày](reports/thuyet_trinh/thuyet_trinh_fashion_mnist.pptx).

## Bắt đầu

Từ thư mục gốc dự án, dùng Python trong môi trường `.venv` đã có:

```powershell
.\.venv\Scripts\python.exe -m demo.du_doan_anh --image demo/examples/sample_19.png
```

Lệnh nạp `models/checkpoints/cnn_plus.pt`, trả top-3. Đổi ảnh thành `sample_2914.png` để xem ví dụ đoán sai. Inference có thể chạy CPU; mọi train/smoke/kiểm tra cập nhật trọng số chỉ chạy Colab GPU.

```powershell
# Chỉ đóng gói mã để upload Colab, không train:
.\.venv\Scripts\python.exe -m scripts.dong_goi_colab
```

Upload `experiments/source.zip` rồi dùng [notebook lựa chọn mô hình](notebooks/05_chon_mo_hinh.ipynb). Thư viện khai báo tại [requirements.txt](requirements.txt); không cần cài lại nếu môi trường hiện có vẫn hoạt động.

## Kết quả đã có

Run `selection_20261104_144952_e58647`, train Tesla T4 trên Colab ngày 04/11/2026:

| Mô hình, seed 42 | Accuracy test |
|---|---:|
| MLP | 88,55% |
| CNN cơ bản | 92,11% |
| CNNPlus + augmentation | **93,70%** |

Cấu hình được chọn bằng validation; 3 seed có accuracy test trung bình 93,80%, độ lệch chuẩn mẫu 0,091 điểm phần trăm. Đọc [báo cáo đánh giá](reports/results/20261104/bao_cao_danh_gia.md). Giữ nguyên split, mô hình và trọng số khi đổi cấu trúc thư mục.

## Chuẩn bị demo và báo cáo

Mở báo cáo đã hiệu đính ở dạng [Word](reports/ban_nop/Bao_cao_Nhom_5_hieu_dinh.docx) hoặc [PDF](reports/ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf). Khi chuẩn bị bảo vệ, xem [10 slide và tài liệu ôn vấn đáp](reports/thuyet_trinh/README.md) cùng [trình tự quay 6 phút 20 giây](demo/kich_ban_trinh_bay.md).

Lệnh `.\demo\chay_demo.ps1 -Mau 183` chạy dự đoán CPU và mở hình. Đổi thành `2914` để trình bày ví dụ sai. [Hướng dẫn demo offline](demo/README.md) có lệnh Python thay thế. [Notebook demo](notebooks/06_demo_du_doan.ipynb) có phần so sánh ba mô hình, ảnh dự đoán sai, bản đồ đặc trưng và ma trận nhầm lẫn.

[Kiểm tra ngày 08/11/2026](reports/verification/20261108/bien_ban_kiem_tra.md): đã chạy lại 10.000 ảnh test cho mỗi checkpoint MLP/CNN/CNNPlus trên CPU; cả 30.000 nhãn dự đoán khớp kết quả Colab. Kiểm tra mã, chia dữ liệu, chuẩn hóa, bảng chỉ số và checkpoint đều đạt. Đây là kiểm tra suy luận với trọng số đã lưu, không phải lượt huấn luyện mới.

Ba checkpoint demo và ảnh mẫu có sẵn trong GitHub; xem [cài đặt trên máy mới](demo/README.md#cài-trên-máy-mới). ZIP, dữ liệu gốc, các trọng số thực nghiệm khác và hướng dẫn AI giữ local theo `.gitignore`. Các notebook đã lưu trên Drive là bằng chứng lịch sử. Bản mã hiện hành dùng cấu trúc thư mục mới và demo offline; các notebook huấn luyện sau sắp xếp chưa chạy lại trên Colab.
