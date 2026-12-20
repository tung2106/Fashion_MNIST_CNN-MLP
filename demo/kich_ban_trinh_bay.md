# Kịch bản demo trước giảng viên

Đề tài: **Phân loại ảnh thời trang bằng CNN**. Giảng viên: **Dương Hiền Thanh**.

## Trình tự quay 6 phút 20 giây

Mở `demo/mo_demo.cmd` trước khi trình bày. Chạy thử ảnh 183, chọn lại **Ảnh #183** để xóa kết quả và ẩn nhãn. Chuyển về slide 1 rồi mới bắt đầu quay. Ứng dụng dùng CPU và các trọng số đã học trên Colab.

| Mốc | Thao tác và lời dẫn |
|---|---|
| 0:00–2:15 | Slide 1–4. Nêu đầu vào và đầu ra. Đọc biểu đồ chia tập từ trái sang phải, đơn vị nghìn ảnh. Slide 4 dùng ảnh 183, kênh 0. |
| 2:15–3:35 | Slide 5–6. Nêu độ chính xác kiểm thử. Chỉ hai nhóm cột trên slide 6. So với điểm ảnh, dùng độ tương phản giúp tách sơ mi và áo khoác tốt hơn nhưng cho kết quả thấp hơn ở cặp sơ mi và áo phông. |
| 3:35–4:05 | Slide 7. Chỉ cột vàng, 94 trong 227 ảnh sơ mi sai bị nhầm thành áo phông. Kết luận và nêu hướng thử ảnh thực tế. |
| 4:05–4:15 | Slide 8. Mời cô quan sát hai ảnh rồi nhấn **Alt + Tab** sang trình duyệt đã mở web Streamlit của nhóm. |
| 4:15–4:55 | Chọn **Ảnh #183**, bấm **Dự đoán**. Chỉ lần lượt ba cột từ trái qua phải. Bấm **Hiện nhãn thật**. MLP chọn áo phông, hai CNN nhận đúng áo sơ mi. |
| 4:55–5:10 | Mở **Đặc trưng**, giữ **Kênh 0**. Chỉ ảnh gốc, Tích chập 1 rồi Tích chập 4. Màu vàng thể hiện kích hoạt mạnh trong từng bản đồ. Vùng tiếp nhận tăng từ 3 × 3 tới 14 × 14 pixel. |
| 5:10–5:30 | Chọn **Ảnh #565**, bấm **Dự đoán** và **Hiện nhãn thật**. Chỉ CNN cơ bản nhận đúng sơ mi. CNNPlus chọn áo phông. |
| 5:30–5:55 | Mở **Che vùng**, bấm **Giảm nhiều nhất**. Chỉ viền vàng ở hàng 2, cột 4 và so sánh hai ảnh. Điểm áo phông giảm từ 58,10% xuống 31,43%, tức 26,67 điểm phần trăm. Áo sơ mi lên đầu. Có 15/49 vị trí làm đổi dự đoán. |
| 5:55–6:20 | Nhấn **Alt + Tab** về PowerPoint rồi sang slide 9 để chốt hai kết quả vừa chạy trên web. Phép che đo độ nhạy, chưa thể kết luận mô hình đã nhận ra cổ áo. Sang slide 10 cảm ơn cô và dừng ghi. |

Nếu ứng dụng gặp lỗi, mở slide 9 và nói rõ đây là kết quả đã lưu. Hình dự phòng gồm [ba dự đoán](../reports/figures/streamlit_183.png), [hai bản đồ](../reports/figures/streamlit_dac_trung_183.png) và [ảnh trước, sau khi che](../reports/figures/streamlit_565.png).

## Chuẩn bị phương án dự phòng

1. Mở đúng thư mục dự án trong VS Code. Ba checkpoint `mlp.pt`, `cnn.pt`, `cnn_plus.pt` trong `models/checkpoints/` và ảnh mẫu đã có trong GitHub theo bản bàn giao ngày 08/11/2026.
2. Trên máy mới, cài theo [README demo](README.md), rồi chạy thử hai lệnh dưới. Demo không cần toàn bộ dữ liệu gốc hoặc artifact train.
3. Chạy thử hai ảnh 183 và 2914. Giữ hai hình trong `demo/output/` làm phương án dự phòng.
4. Mở [bộ thuyết trình và ôn vấn đáp](../reports/thuyet_trinh/README.md). Phần dưới dùng để thử máy và luyện trả lời, nằm ngoài thời gian quay.

```powershell
.\demo\chay_demo.ps1 -Mau 183
.\demo\chay_demo.ps1 -Mau 2914
```

Nếu PowerShell chặn chạy tệp `.ps1`, dùng trực tiếp hai lệnh dưới; không cần đổi chính sách máy:

```powershell
.\.venv\Scripts\python.exe -m demo.so_sanh_mo_hinh --sample 183
Invoke-Item -LiteralPath 'demo/output/sample_183.png'
```

Đổi `183` thành `2914` ở cả hai dòng để mở ví dụ sai. Để thử mà không mở cửa sổ ảnh, thêm `-KhongMoAnh` vào lệnh `chay_demo.ps1`.

## Những câu cần giải thích được

**Train, validation và test khác nhau thế nào?** Train cập nhật trọng số. Validation chọn checkpoint và cấu hình. Test báo cáo chất lượng cấu hình đã chốt. Không chỉnh mô hình dựa trên kết quả test.

**Vì sao CNN thường phù hợp với ảnh hơn MLP trong bài này?** CNN khai thác vùng lân cận và dùng cùng bộ lọc ở nhiều vị trí. MLP vẫn giữ giá trị pixel khi flatten nhưng không có cấu trúc tích chập đó. Kết quả của nhóm cho thấy CNN tốt hơn trong thiết lập đã thử.

**Logits và loss là gì?** Logits là 10 điểm đầu ra cho 10 lớp. Cross-Entropy đo mức không phù hợp giữa các điểm này và nhãn đúng; không so sánh từng pixel. Trong train, gradient được tính từ loss và Adam cập nhật trọng số.

**Vì sao có ba con số epoch khác nhau?** Epoch tối đa là ngân sách; epoch đã chạy có thể ít hơn do early stopping; epoch checkpoint là lần có validation loss thấp nhất. Chúng không nhất thiết bằng nhau.

**Chọn mô hình bằng loss hay F1?** Trong mỗi lượt train chọn checkpoint theo validation loss nhỏ nhất. Giữa các cấu hình chọn theo macro-F1 validation cao nhất, hòa thì chọn loss thấp hơn.

**CNNPlus có phải chỉ thêm Dropout không?** Không. CNNPlus thay nhiều yếu tố: bốn convolution, BatchNorm, Dropout và số kênh. Tác động riêng của từng kỹ thuật được xem qua các đối chứng một yếu tố trên CNN gốc.

**Augmentation có luôn tốt không?** Không. Với seed và ngân sách đã thử, augmentation riêng trên CNN cơ bản không tăng macro-F1 validation. Nó giúp khi kết hợp CNNPlus. Không suy rộng từ một thí nghiệm thành quy luật.

**Vì sao demo dùng seed 42 dù seed khác có test cao hơn?** Seed demo được định trước. Chọn seed bằng test sẽ biến test thành dữ liệu lựa chọn.

**Feature maps có giải thích chính xác vì sao dự đoán sai không?** Chúng cho thấy các kích hoạt và gợi ý để phân tích. Chưa đủ chứng minh một kênh cụ thể gây lỗi hoặc một vùng ảnh có ý nghĩa ngữ nghĩa cố định.

**Demo có học thêm mỗi khi bấm chạy không?** Không. Nó dùng `eval()` và `inference_mode()`, không có optimizer hoặc bước cập nhật trọng số. Chạy lại chỉ tính dự đoán từ trọng số đã lưu.

## Khi có sự cố

- Nếu thiếu checkpoint: bổ sung đúng ba tệp đã kiểm chứng; không train ngay trong buổi demo.
- Nếu thiếu thư viện: dùng máy đã chuẩn bị và kiểm tra trước. Môi trường tham khảo ghi ở `training/configs/moi_truong.json`.
- Nếu không chạy được trực tiếp: mở hình đã xuất và nói rõ đây là kết quả đã chạy trước đó. Không trình bày hình lưu sẵn như một lượt dự đoán vừa chạy.
- Nếu ảnh đầu vào bị từ chối: demo hiện nhận ảnh xám 28×28, không nhận trực tiếp ảnh màu điện thoại.

Nguồn số liệu: [bảng kết quả và phân tích](../reports/results/20261104/bao_cao_danh_gia.md). Mỗi thành viên nên tự chạy hai ví dụ và giải thích được luồng dữ liệu trước khi trình bày.
