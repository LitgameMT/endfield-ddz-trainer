@echo off
chcp 65001 >nul
cd /d "%~dp0"

where pythonw >nul 2>nul
if %errorlevel%==0 (
    start "" pythonw app.py
    exit /b 0
)

where python >nul 2>nul
if %errorlevel%==0 (
    python app.py
    pause
    exit /b 0
)

echo [错误] 未找到 Python，请先安装 Python 3.10+ 并勾选 "Add python.exe to PATH"，然后运行 pip install -r requirements.txt
pause
