# Demo phân loại ảnh thời trang bằng Streamlit

Nhấp đúp **mo_demo.cmd** trên Windows. Giữ cửa sổ lệnh mở trong buổi trình bày. Hoặc mở PowerShell tại thư mục gốc rồi chạy:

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

- Có hai tệp `t10k-images-idx3-ubyte` và `t10k-labels-idx1-ubyte` trong `data/raw/FashionMNIST/raw/` thì chọn được ID 0–9999. Chép đúng hai tệp này nếu muốn dùng đủ tập test trên máy khác. Không cần ảnh train.
- Thiếu một trong hai tệp, giao diện tự dùng 8 ảnh trong `demo/examples/`. Có thể thêm `?mau=1` vào địa chỉ trang để thử chế độ này. Nếu mã kiểm tra tệp sai, dùng lại cặp tệp gốc.
- Cần sao chép cả mã mới, thư mục `.streamlit`, ba checkpoint, ảnh mẫu và requirements.txt. Bản chỉ có mã cũ trên Git có thể thiếu Streamlit.

### Cài trên máy mới

Từ thư mục dự án có mã mới, dùng Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run demo/giao_dien.py
```

### Khi cần lưu hình dự phòng

Lệnh gọn để dự đoán và tự mở hình: `.\demo\chay_demo.ps1 -Mau 183`.
Đổi `183` thành `2914` để xem ví dụ sai. [Kịch bản trình bày](kich_ban_trinh_bay.md) có thứ tự demo 7 phút, câu hỏi thường gặp và cách chuẩn bị máy.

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
