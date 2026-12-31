@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "APP=%~dp0Đồ án nhận diện bệnh tôm"
set "TEMP=%APP%\work\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
set "PATH=%APP%\work\python312;%PATH%"
echo Đang khởi động, vui lòng giữ cửa sổ này... 
"%APP%\work\python312\python.exe" -I -S -B -X utf8 "%~dp0ĐỒ ÁN 2 - NHẬN DIỆN BỆNH TÔM.py" %*
set "RET=%errorlevel%"
if not "%RET%"=="0" pause
exit /b %RET%
