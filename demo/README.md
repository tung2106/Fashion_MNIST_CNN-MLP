# Demo phân loại ảnh thời trang bằng Streamlit

Trên Windows, mở **[2_Chay_demo.cmd](../2_Chay_demo.cmd)** ở thư mục gốc. Lần đầu tệp này tự gọi trình cài đặt khi chưa có Streamlit trong `.venv`. Lối mở cũ [mo_demo.cmd](mo_demo.cmd) vẫn dùng được. Nếu đã cài, bạn cũng có thể mở PowerShell tại thư mục gốc và chạy lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m streamlit run demo/giao_dien.py --server.address 127.0.0.1
```

Nếu trình duyệt không tự mở, chọn địa chỉ in trong terminal. Dừng bằng Ctrl+C. Giao diện chỉ chạy trên máy này, không gửi ảnh ra ngoài. Streamlit giữ ba mô hình trong bộ nhớ. PyTorch chạy trên CPU với trọng số cố định.

1. Nhập ID rồi nhấn Enter, chọn **Ngẫu nhiên** hoặc dùng một trong ba nút mẫu. Khi đổi ảnh, kết quả cũ và nhãn thật đều được ẩn.
2. Chọn **Ảnh #183**, bấm **Dự đoán**. Đọc ba cột MLP, CNN cơ bản, CNNPlus và ba thanh điểm của CNNPlus. Bấm **Hiện nhãn thật**. Dấu ✓ và ✕ cho biết từng mô hình đúng hay sai. Điểm softmax thuộc một ảnh, còn độ chính xác ban đầu tính trên 10.000 ảnh.
3. Mở **Đặc trưng** ở **Kênh 0**. Từ trái qua phải là ảnh gốc và kích hoạt sau ReLU tại lớp tích chập 1 (`features.2`, 28 × 28) và 4 (`features.12`, 14 × 14). Thử đổi kênh từ 0 đến 3. Vùng vàng biểu thị phản hồi mạnh trong từng bản đồ. Mỗi bản đồ có thang riêng và hai lớp dùng các bộ lọc khác nhau. [Xem ảnh minh họa](../reports/figures/streamlit_dac_trung_183.png).
4. Chọn **Ảnh #565**, bấm **Dự đoán**, **Hiện nhãn thật** rồi **Che vùng**. Chọn hàng, cột từ 1 đến 7 hoặc bấm **Giảm nhiều nhất**. Viền vàng chỉ ô 4 × 4 pixel đã tô đen và vị trí tương ứng trên lưới. Xanh càng đậm, điểm lớp ban đầu càng giảm.
5. Đối chiếu [ảnh trước và sau che](../reports/figures/streamlit_565.png). Ở hàng 2, cột 4, điểm **áo phông** giảm từ 58,10% xuống 31,43% (26,67 điểm phần trăm). Áo sơ mi lên đầu. Đây là phép thử độ nhạy, chưa đủ xác định nguyên nhân nhầm. Ảnh gốc và trọng số giữ nguyên.

### Dữ liệu khi đổi máy

- Hai tệp lệnh ở thư mục gốc tự tải riêng ảnh và nhãn kiểm thử từ [Fashion-MNIST của Zalando](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion). Nếu nguồn này lỗi, chương trình thử bản sao trên máy chủ TensorFlow. Dung lượng tải khoảng 4,43 MB, sau giải nén khoảng 7,85 MB.
- Chương trình lưu `t10k-images-idx3-ubyte` và `t10k-labels-idx1-ubyte` trong `data/raw/FashionMNIST/raw/`. Mỗi lần mở, chương trình đối chiếu SHA-256 với tập đã dùng trên Colab. Chỉ tệp thiếu hoặc không khớp mới được tải lại. Không tải ảnh huấn luyện.
- Khi có đủ dữ liệu, giao diện ghi **10.000 ảnh kiểm thử · CPU**, cho chọn ID **0–9999** và chạy được khi ngoại tuyến. Nếu chưa đủ, có thể dùng 8 ảnh dự phòng. Đóng demo rồi mở lại `2_Chay_demo.cmd` khi có Internet để thử lại. Nếu đã có hai tệp gốc, có thể chép vào đúng thư mục trên.
- Trên máy đã cài phiên bản cũ, cập nhật mã rồi mở lại `2_Chay_demo.cmd`. Nếu chạy lệnh Python thủ công, dùng `python -m data.tai_du_lieu_demo` trong môi trường dự án trước khi mở Streamlit. Thêm `?mau=1` vào địa chỉ trang để thử riêng 8 ảnh mẫu.

### Cài trên máy mới

1. Dùng Windows x64, kết nối Internet và nhấp đúp [1_Cai_dat.cmd](../1_Cai_dat.cmd) để chuẩn bị trước. Nếu thiếu Python 3.12 64-bit, nhấn **C** để đồng ý cài bằng WinGet cho tài khoản hiện tại hoặc **K** để tự cài.
2. Đợi tạo môi trường `.venv`, cài các thư viện, tải và xác minh đủ 10.000 ảnh cùng nhãn. Bước cuối thử ba mô hình trên 8 ảnh mẫu để kiểm tra nhanh. Mở [2_Chay_demo.cmd](../2_Chay_demo.cmd) để trình bày.
3. Mở ảnh **183** và chọn **Dự đoán** để thử. Sau khi cài đặt, demo dùng được khi không có mạng.

Nếu máy thiếu WinGet, cài [Python 3.12 cho Windows 64-bit](https://www.python.org/downloads/windows/) rồi mở lại tệp cài đặt. Nếu tải thư viện bị ngắt, kiểm tra kết nối và chạy lại `1_Cai_dat.cmd`. Nếu môi trường cũ báo sai phiên bản Python, đóng demo, đổi tên thư mục `.venv` để giữ bản cũ rồi cài lại.

Có thể cài thủ công bằng PowerShell từ thư mục gốc nếu máy đã có Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.tai_du_lieu_demo
.\.venv\Scripts\python.exe -m streamlit run demo/giao_dien.py
```

### Khi cần lưu hình dự phòng

Chạy `.\demo\chay_demo.ps1 -Mau 183` để dự đoán và mở hình.
Đổi `183` thành `2914` để xem ví dụ sai. [Kịch bản trình bày](kich_ban_trinh_bay.md) có thứ tự thuyết trình và demo trong 6 phút 20 giây, câu hỏi thường gặp và cách chuẩn bị máy.

Mở terminal PowerShell ở thư mục gốc dự án và chạy từng cặp lệnh.

```powershell
.\.venv\Scripts\python.exe -m demo.so_sanh_mo_hinh --sample 183
Invoke-Item -LiteralPath 'demo/output/sample_183.png'

.\.venv\Scripts\python.exe -m demo.so_sanh_mo_hinh --sample 2914
Invoke-Item -LiteralPath 'demo/output/sample_2914.png'
```

Có thể đổi ID thành 19, 1, 6, 4, 565 hoặc 3531. Lệnh đầu trong mỗi cặp chạy dự đoán thật và lưu hình. Lệnh sau mở hình để trình chiếu. Khi cần, giữ sẵn hai hình đã xuất để mở trực tiếp. Nếu chuyển sang máy khác, cần môi trường Python với các thư viện trong [requirements.txt](../requirements.txt) và ba checkpoint trong `models/checkpoints`.

[Notebook trình bày](../notebooks/06_demo_du_doan.ipynb) có các ô và hình kết quả theo đúng thứ tự bên dưới. Để chạy lại trong VS Code, chọn kernel Python của dự án có `ipykernel`.

## Trình bày với ảnh xuất sẵn khi không mở được giao diện

| Thời lượng | Thao tác | Nội dung để nói |
|---|---|---|
| 45 giây | Mở ảnh #183 | Một ảnh xám 28×28 đi vào mô hình. Mô hình trả điểm cho 10 lớp và lấy lớp có điểm cao nhất. |
| 90 giây | Xem kết quả ảnh #183 | Nhãn thật là Shirt. MLP đoán T-shirt/top. Hai CNN đoán đúng Shirt. MLP trải phẳng ảnh thành 784 giá trị, còn các lớp tích chập học những mẫu ở các vùng lân cận bằng bộ lọc dùng chung. |
| 60 giây | Mở ảnh #2914 | Nhãn thật là Sneaker. CNNPlus đoán Ankle boot với điểm softmax khoảng 99,9954%. Điểm cao vẫn có thể đi kèm dự đoán sai. |
| 90 giây | Mở [bản đồ đặc trưng #19](../reports/results/20261104/features_19.png) | Chuẩn hóa là tiền xử lý. Các ô màu thể hiện kích hoạt do CNN học được, từ tầng đầu 28×28 đến tầng sâu 14×14. Chỉ ra vùng nào nổi lên hoặc thay đổi giữa hai tầng. |
| 90 giây | Mở [ma trận nhầm lẫn](../reports/results/20261104/CNNPlus_confusion.png) và [bảng kết quả](../reports/results/20261104/bao_cao_danh_gia.md) | Accuracy trên 10.000 ảnh là 88,55% với MLP, 92,11% với CNN cơ bản và 93,70% với CNNPlus. Có 94 ảnh Shirt bị đoán thành T-shirt/top. Hai ảnh demo được chọn để minh họa từng trường hợp. |

`examples/labels.json` ghi ID trong tập test, nhãn thật và kết quả gốc của CNNPlus. Lệnh dưới chỉ in top 3 dưới dạng văn bản. Cả hai lệnh dự đoán dùng chung `models.du_doan`.

```powershell
.\.venv\Scripts\python.exe -m demo.du_doan_anh --image demo/examples/sample_183.png
```
