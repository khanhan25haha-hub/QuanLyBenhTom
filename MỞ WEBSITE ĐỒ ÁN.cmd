@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "DU_AN="
for /d %%P in ("%~dp0*") do if exist "%%~fP\app.py" if exist "%%~fP\.venv\Scripts\python.exe" set "DU_AN=%%~fP"
if not defined DU_AN (
    echo Không tìm thấy thư mục mã nguồn và Python của đồ án.
    pause
    exit /b 1
)
"%DU_AN%\.venv\Scripts\python.exe" "%~dp0ĐỒ ÁN 2 - NHẬN DIỆN BỆNH TÔM.py"
if errorlevel 1 pause
endlocal
