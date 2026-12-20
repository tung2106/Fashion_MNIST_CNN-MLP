@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\python.exe" -m data.tai_du_lieu_demo
    if errorlevel 1 echo Dùng 8 ảnh mẫu dự phòng nếu chưa có đủ dữ liệu.
) else (
    call 1_Cai_dat.cmd --auto
    if errorlevel 1 (
        popd
        exit /b 1
    )
)
echo Đang mở demo Fashion-MNIST. Giữ cửa sổ này mở trong khi trình bày.
echo Nếu trình duyệt không tự mở, dùng địa chỉ bên dưới. Nhấn Ctrl+C để dừng.
".venv\Scripts\python.exe" -m streamlit run demo/giao_dien.py --server.address 127.0.0.1
if errorlevel 1 (
    echo Không mở được demo. Xem lỗi phía trên hoặc chạy lại 1_Cai_dat.cmd.
    popd
    pause
    exit /b 1
)
popd
exit /b 0
