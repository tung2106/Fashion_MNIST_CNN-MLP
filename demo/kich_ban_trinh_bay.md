# Kịch bản demo trước giảng viên

Đề tài: **Phân loại ảnh thời trang bằng CNN**. Giảng viên: **TS. Dương Thị Hiền Thanh**.

## Trình tự quay 7 phút

Mở `2_Chay_demo.cmd` trước khi trình bày. Chạy thử ảnh 183, chọn lại **Ảnh #183** để xóa kết quả và ẩn nhãn. Chuyển về slide 1 rồi mới bắt đầu quay. Ứng dụng dùng CPU và các trọng số đã học trên Colab.

| Mốc | Thao tác và lời dẫn |
|---|---|
| 0:00–0:21 | Slide 1–2. Giới thiệu đề tài và nội dung báo cáo. |
| 0:21–1:00 | Slide 3–4. Nêu đầu vào, đầu ra. Đọc số ảnh theo đơn vị nghìn. Chỉ hai chiếc bốt để giải thích lật ảnh. |
| 1:00–1:30 | Slide 5. MLP dùng cả dãy 784 số. CNN quét từng vùng. Bộ lọc minh họa cho kết quả 4 − 2 = 2. |
| 1:30–2:00 | Slide 6. CNNPlus tăng từ hai lên bốn lớp tích chập. So sánh hai bản đồ ở kênh 0 của ảnh 183. |
| 2:00–2:35 | Slide 7. Cross-Entropy đo sai số, lan truyền ngược tính gradient, Adam cập nhật trọng số. |
| 2:35–3:05 | Slide 8. Chọn CNNPlus có tăng cường ảnh vì Macro-F1 kiểm định đạt 94,30%, cao nhất trong bảy cấu hình thử với seed 42. |
| 3:05–3:25 | Slide 9. CNNPlus đạt 93,70% trên tập kiểm thử. Có 217 ảnh CNN cơ bản đúng mà CNNPlus sai. |
| 3:25–3:55 | Slide 10. Chỉ hai ô cùng độ sáng, khác hướng biên. Đo hai hướng trên 49 ô để có 98 giá trị thủ công. |
| 3:55–4:30 | Slide 11. So sánh mức độ tách lớp trên hai cặp áo. Tương phản giúp ở cặp sơ mi và áo khoác, nhưng kém hơn điểm ảnh ở cặp sơ mi và áo phông. |
| 4:30–4:40 | Slide 12. Mời cô quan sát hai ảnh, nhấn **Alt + Tab** sang Streamlit. |
| 4:40–5:15 | Chọn **Ảnh #183**, bấm **Dự đoán**. Chỉ ba cột. Bấm **Hiện nhãn thật**. MLP chọn áo phông, hai CNN nhận đúng sơ mi. |
| 5:15–5:33 | Mở **Đặc trưng**, giữ **Kênh 0**. So sánh bản đồ ở lớp tích chập 1 và 4. Màu vàng chỉ kích hoạt mạnh trong từng bản đồ. |
| 5:33–5:50 | Chọn **Ảnh #565**, bấm **Dự đoán** rồi **Hiện nhãn thật**. Chỉ CNN cơ bản nhận đúng. Đây là một trong 217 ảnh đã nêu ở slide 9. |
| 5:50–6:20 | Mở **Che vùng**, bấm **Giảm nhiều nhất**. Chỉ hàng 2, cột 4. Điểm áo phông giảm từ 58,10% còn 31,43%. Có 15/49 vị trí làm đổi dự đoán. |
| 6:20–6:35 | Nhấn **Alt + Tab** về slide 12 rồi sang slide 13. So sánh 0 và 15 lần đổi lớp, nêu giới hạn của phép che. |
| 6:35–6:55 | Slide 14. Chỉ 94 ảnh sơ mi bị nhầm thành áo phông. Nêu hướng thử ảnh điện thoại. |
| 6:55–7:00 | Slide 15. Cảm ơn cô và dừng ghi hình. |

Nếu ứng dụng gặp lỗi, mở slide 13 và nói rõ đây là kết quả đã lưu. Hình dự phòng gồm [ba dự đoán](../reports/figures/streamlit_183.png), [hai bản đồ](../reports/figures/streamlit_dac_trung_183.png) và [ảnh trước, sau khi che](../reports/figures/streamlit_565.png).

## Chuẩn bị phương án dự phòng

1. Mở đúng thư mục dự án trong VS Code. Ba checkpoint `mlp.pt`, `cnn.pt`, `cnn_plus.pt` trong `models/checkpoints/` và ảnh mẫu đã có trong GitHub theo bản bàn giao ngày 08/11/2026.
2. Trên máy mới, cài theo [README demo](README.md), rồi chạy thử hai lệnh dưới. Demo không cần toàn bộ dữ liệu gốc hoặc artifact train.
3. Chạy thử hai ảnh 183 và 565. Giữ hai hình trong `demo/output/` làm phương án dự phòng cho phần so sánh. Slide 13 có sẵn kết quả che vùng.
4. Mở [bộ thuyết trình và ôn vấn đáp](../reports/thuyet_trinh/README.md). Phần dưới dùng để thử máy và luyện trả lời, nằm ngoài thời gian quay.

```powershell
.\demo\chay_demo.ps1 -Mau 183
.\demo\chay_demo.ps1 -Mau 565
```

Nếu PowerShell chặn chạy tệp `.ps1`, dùng trực tiếp hai lệnh dưới; không cần đổi chính sách máy:

```powershell
.\.venv\Scripts\python.exe -m demo.so_sanh_mo_hinh --sample 183
Invoke-Item -LiteralPath 'demo/output/sample_183.png'
```

Đổi `183` thành `565` ở cả hai dòng để mở ảnh sơ mi mà CNNPlus nhận nhầm. Ảnh `2914` là ví dụ bổ sung trong [notebook thực hành](../notebooks/06_demo_du_doan.ipynb). Để thử mà không mở cửa sổ ảnh, thêm `-KhongMoAnh` vào lệnh `chay_demo.ps1`.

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
