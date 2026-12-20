@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "venv=.venv\Scripts\python.exe"
set "check=import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"

echo [1/4] Kiểm tra Python 3.12 64-bit và môi trường của dự án...
if exist "%venv%" goto :packages
call :find_python
if defined python_cmd goto :create
where.exe winget.exe >nul 2>&1 || goto :manual
choice /c CK /n /m "Chưa có Python 3.12. Cài cho tài khoản này bằng WinGet? [C] Có / [K] Không: "
if not "%errorlevel%"=="1" goto :manual
winget install --exact --id Python.Python.3.12 --source winget --scope user --architecture x64
if errorlevel 1 goto :manual
call :find_python
if not defined python_cmd goto :manual

:create
%python_cmd% -m venv .venv
if errorlevel 1 goto :failed

:packages
"%venv%" -c "%check%"
if errorlevel 1 (
    echo Môi trường .venv không dùng được. Đổi tên thư mục .venv rồi chạy lại.
    goto :failed
)
echo [2/4] Cài thư viện vào .venv. Lần đầu cần Internet và có thể mất vài phút.
"%venv%" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt
if errorlevel 1 goto :failed
echo [3/4] Chuẩn bị 10.000 ảnh kiểm thử và nhãn. Lần đầu tải khoảng 4,43 MB.
set "limited="
"%venv%" -m data.tai_du_lieu_demo
if errorlevel 1 set "limited=1"
echo [4/4] Thử 3 mô hình trên 8 ảnh mẫu bằng CPU...
"%venv%" -c "import streamlit, matplotlib; from tests.kiem_tra_demo import main; main(samples_only=True)"
if errorlevel 1 goto :failed
if defined limited (
    echo Chỉ có 8 ảnh mẫu dự phòng. Mở lại 2_Chay_demo.cmd khi có mạng để tải đủ.
) else (
    echo Đã cài đặt và kiểm tra xong.
)
popd
if /i "%~1"=="--auto" exit /b 0
echo Nhấp đúp 2_Chay_demo.cmd để mở chương trình.
pause
exit /b 0

:find_python
set "python_cmd="
py -3.12 -c "%check%" >nul 2>&1 && (
    set "python_cmd=py -3.12"
    exit /b 0
)
for %%P in (python.exe) do set "path_python=%%~$PATH:P"
if /i "%path_python%"=="%LocalAppData%\Microsoft\WindowsApps\python.exe" set "path_python="
if /i "%path_python%"=="%UserProfile%\AppData\Local\Microsoft\WindowsApps\python.exe" set "path_python="
for %%P in (
    "%LocalAppData%\Programs\Python\Python312\python.exe"
    "%UserProfile%\AppData\Local\Programs\Python\Python312\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%path_python%"
) do (
    if exist "%%~P" (
        "%%~P" -c "%check%" >nul 2>&1 && (
            set python_cmd="%%~P"
            exit /b 0
        )
    )
)
exit /b 1

:manual
echo Cài Python 3.12 64-bit từ https://www.python.org/downloads/windows/ rồi chạy lại.
:failed
echo Cài đặt chưa hoàn tất. Xem lỗi phía trên và hướng dẫn trong demo\README.md.
popd
pause
exit /b 1
