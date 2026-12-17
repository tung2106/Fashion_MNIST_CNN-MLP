# Báo cáo và kết quả trình bày

- **Báo cáo đã hiệu đính** gồm [bản Word](ban_nop/Bao_cao_Nhom_5_hieu_dinh.docx) và [bản PDF 39 trang](ban_nop/Bao_cao_Nhom_5_hieu_dinh.pdf).
- [Bộ thuyết trình và tài liệu ôn vấn đáp](thuyet_trinh/README.md) gồm 14 slide chính, 4 slide dự phòng và 45 câu hỏi ôn tập. Slide 9–11 và câu 25–32 tập trung vào thiết kế và so sánh đặc trưng.
- Bìa không đánh số. Lời nói đầu, mục lục và hai danh mục nằm ở trang i–v. Chương 1 bắt đầu từ trang 1.
- Trang 4–5 so sánh MLP với CNN. Trang 14–16 trình bày cách kiểm tra ảnh trùng và thiết kế đặc trưng. Trang 25–30 phân tích lỗi, điểm softmax, đặc trưng, phép che vùng và ứng dụng Streamlit. Tài liệu tham khảo nằm ở trang 32–33.
- [Cách tính và số liệu bổ sung](results/dac_trung/README.md) cho mục 3.2, 4.4, 5.5, 5.6 và Bảng 5.5 gồm mã đối chiếu và ba bảng CSV.
- [Phân tích che vùng](results/che_vung/README.md) và [kết quả định lượng](results/che_vung/shirt.json) dùng ở mục 5.9, cùng ảnh chụp Streamlit tại mục 5.10.
- [Biên bản kiểm tra ngày 08/11/2026](verification/20261108/bien_ban_kiem_tra.md): kiểm tra mã, dữ liệu, checkpoint và chạy lại 10.000 ảnh test cho mỗi mô hình.
- [Kịch bản demo 7 phút](../demo/kich_ban_trinh_bay.md): thao tác trình chiếu, nội dung giải thích, câu hỏi thường gặp và phương án dự phòng.
- [Thông tin nhóm](thong_tin_nhom.json): tên đề tài, giảng viên, họ tên và mã sinh viên.
- [results/20261104/bao_cao_danh_gia.md](results/20261104/bao_cao_danh_gia.md): đánh giá đã chạy, 7 cấu hình, 3 seed, lỗi, đặc trưng và đối chiếu góp ý của cô.
- `results/20261104/`: bảng CSV/JSON, đường học, ma trận và feature maps cùng run/checkpoint.
- `figures/`: hình minh họa bổ sung cho báo cáo; không thay thế hoặc sửa kết quả gốc trong `results/`.

Đây là các bản kết quả đã chọn để đưa vào Git. Log đầy đủ, weights, splits và ZIP gốc nằm ở `experiments/runs/` trên máy; không sửa số liệu để làm báo cáo. Báo cáo và mã nhóm trước giữ riêng tại `D:\Tham khảo nhóm trước`, ngoài dự án này.
