@echo off
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay .venv. Xem demo\README.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run demo/giao_dien.py --server.address 127.0.0.1
if errorlevel 1 pause
