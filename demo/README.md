# Demo phân loại ảnh thời trang bằng Streamlit

Trên Windows, nhấp đúp **[2_Chay_demo.cmd](../2_Chay_demo.cmd)** trong thư mục gốc. Lần đầu, chương trình tự gọi [1_Cai_dat.cmd](../1_Cai_dat.cmd) nếu chưa có Streamlit trong `.venv`. Tệp [mo_demo.cmd](mo_demo.cmd) cũng gọi cùng lệnh này.

Giữ cửa sổ lệnh mở. Nếu trình duyệt không tự mở, dùng địa chỉ hiển thị trong cửa sổ lệnh. Nhấn `Ctrl+C` để dừng. Ba mô hình dùng trọng số đã lưu và chạy trên CPU.

## Hai ảnh dùng trong bài thuyết trình

Theo [kịch bản 7 phút](kich_ban_trinh_bay.md), chuyển từ slide 12 sang ứng dụng lúc **4:40** và trở lại slide 13 lúc **6:20**. Thử trước các bước dưới đây. Bấm lại **Ảnh #183** để ẩn nhãn và xóa kết quả trước khi quay.

| Mốc | Thao tác | Kết quả cần chỉ ra |
|---|---|---|
| 4:40 | Chọn **Ảnh #183** → **Dự đoán** → **Hiện nhãn thật** | [MLP chọn áo phông, cả hai CNN chọn đúng áo sơ mi](../reports/figures/streamlit_183.png). Ba thanh bên phải là ba lớp CNNPlus chấm điểm cao nhất. |
| 5:15 | Chọn **Đặc trưng** → **Kênh 0** | [Hai bản đồ kích hoạt](../reports/figures/streamlit_dac_trung_183.png) sau ReLU ở lớp tích chập 1 và 4 có kích thước 28 × 28 và 14 × 14. Vùng vàng cho thấy phản hồi mạnh trong từng bản đồ. |
| 5:33 | Chọn **Ảnh #565** → **Dự đoán** → **Hiện nhãn thật** | Nhãn thật cũng là áo sơ mi. Chỉ CNN cơ bản nhận đúng. MLP và CNNPlus cùng chọn áo phông. |
| 5:50 | Chọn **Che vùng** → **Giảm nhiều nhất** | [Ô viền vàng ở hàng 2, cột 4](../reports/figures/streamlit_565.png) làm điểm áo phông giảm từ 58,10% xuống 31,43%. Áo sơ mi lên đầu. |

Bạn cũng có thể nhập ID rồi nhấn Enter hoặc chọn **Ngẫu nhiên**. Mỗi khi đổi ảnh, bấm **Dự đoán** trước khi xem nhãn hay chuyển chế độ.

- **Đặc trưng** cho phép đổi kênh từ 0 đến 3. Mỗi bản đồ có thang màu riêng. Hai kênh cùng số ở hai lớp dùng các bộ lọc khác nhau.
- **Che vùng** thử riêng từng ô 4 × 4 pixel trên lưới 7 × 7. Xanh càng đậm, điểm của lớp đứng đầu ban đầu càng giảm. Ảnh #183 giữ nguyên dự đoán ở cả 49 vị trí, còn ảnh #565 đổi lớp ở 15 vị trí. [Cách đo và giới hạn](../reports/results/che_vung/README.md) giải thích vì sao chưa thể kết luận chi tiết nào của áo gây nhầm.

## Cài trên máy mới

Lần đầu cần Internet. Có thể chạy thẳng `2_Chay_demo.cmd`, hoặc chạy riêng `1_Cai_dat.cmd` để chuẩn bị máy trước buổi trình bày.

1. Trình cài đặt kiểm tra Python 3.12 64-bit. Nếu thiếu, chọn **C** để cài bằng WinGet hoặc **K** để tự cài [Python cho Windows](https://www.python.org/downloads/windows/).
2. Chương trình tạo môi trường `.venv`, cài [thư viện](../requirements.txt), tải tập kiểm thử và thử [ba mô hình](../models/checkpoints/README.md) trên 8 ảnh mẫu.
3. Mở `2_Chay_demo.cmd` và kiểm tra dòng **10.000 ảnh kiểm thử · CPU**. Nếu cài thư viện bị gián đoạn, kết nối lại mạng rồi chạy `1_Cai_dat.cmd`. Nếu phiên bản Python trong `.venv` không phù hợp, đóng demo, đổi tên thư mục này để giữ bản cũ và cài lại.

Nếu muốn cài thủ công, mở PowerShell tại thư mục gốc có Python 3.12 rồi chạy lần lượt các lệnh sau.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.tai_du_lieu_demo
.\.venv\Scripts\python.exe -m streamlit run demo/giao_dien.py --server.address 127.0.0.1
```

## Dữ liệu khi đổi máy

- Trình cài đặt tải riêng ảnh và nhãn kiểm thử từ [Fashion-MNIST của Zalando](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion). Nếu nguồn này lỗi, chương trình thử máy chủ TensorFlow. Hai tệp có dung lượng khoảng 4,43 MB khi tải và 7,85 MB sau giải nén.
- Mỗi lần khởi động bằng `2_Chay_demo.cmd`, chương trình kiểm tra SHA-256 của `t10k-images-idx3-ubyte` và `t10k-labels-idx1-ubyte` trong `data/raw/FashionMNIST/raw/`. Chỉ tệp thiếu hoặc sai mới cần tải lại. Khi đủ dữ liệu, bạn có thể dùng các ID 0–9999 ngoại tuyến.
- Nếu chỉ thấy **8 ảnh mẫu**, cả hai ảnh trình bày vẫn dùng được. Mở lại `2_Chay_demo.cmd` khi có mạng để tải đủ dữ liệu. Thêm `?mau=1` vào địa chỉ trang để thử chế độ dự phòng.

## Khi cần lưu hình dự phòng

Nếu ứng dụng gặp lỗi trong lúc quay, mở slide 13 trong [bản trình chiếu](../reports/thuyet_trinh/README.md) và nói rõ đây là kết quả đã lưu. Để chuẩn bị thêm ảnh so sánh ba mô hình, chạy từ thư mục gốc trong PowerShell.

```powershell
.\demo\chay_demo.ps1 -Mau 183
.\demo\chay_demo.ps1 -Mau 565
```

Nếu PowerShell chặn tệp `.ps1`, dùng hai lệnh dưới. Thay `183` bằng `565` ở cả hai dòng để xuất ảnh thứ hai.

```powershell
.\.venv\Scripts\python.exe -m demo.so_sanh_mo_hinh --sample 183
Invoke-Item -LiteralPath 'demo/output/sample_183.png'
```

Công cụ xuất hình chỉ nhận [8 ID mẫu](examples/labels.json) gồm 1, 4, 6, 19, 183, 565, 2914 và 3531. Muốn xem ba điểm cao nhất của CNNPlus dạng văn bản, dùng lệnh sau với ảnh xám 28 × 28 pixel.

```powershell
.\.venv\Scripts\python.exe -m demo.du_doan_anh --image demo/examples/sample_183.png
```

[Notebook thực hành](../notebooks/06_demo_du_doan.ipynb) dùng thêm **ảnh #2914** để minh họa trường hợp điểm cao vẫn sai. CNNPlus chọn bốt thấp cổ với điểm 99,9954% dù nhãn thật là giày thể thao. Khi chạy lại trong VS Code, chọn môi trường Python của dự án có `ipykernel`.
