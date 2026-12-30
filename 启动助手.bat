@echo off
setlocal
cd /d "%~dp0"

rem 依次尝试候选解释器，只使用能成功导入依赖的解释器，避免 pythonw 静默闪退
set "PYEXE="

call :try "F:/AppData/workbuddy/.workbuddy/binaries/python/envs/default/Scripts/pythonw.exe"
if not defined PYEXE call :try "C:/Users/lenovo/.workbuddy/binaries/python/envs/default/Scripts/pythonw.exe"

for /f "delims=" %%p in ('where pythonw 2^>nul') do (
    if not defined PYEXE call :try "%%p"
)
for /f "delims=" %%p in ('where python 2^>nul') do (
    if not defined PYEXE call :try "%%p"
)

if not defined PYEXE (
    echo [错误] 没有找到装好依赖的 Python 环境（需要 PySide6、douzero、torch 等）。
    echo 请在你准备使用的 Python 里执行：
    echo   python -m pip install -r requirements.txt
    echo 预检报错详情见 app_error.log
    pause
    exit /b 1
)

echo 使用解释器: %PYEXE%
start "EndfieldDdzTrainer" "%PYEXE%" app.py
exit /b 0

:try
if defined PYEXE exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import app, engine" >nul 2>>app_error.log
if %errorlevel%==0 (
    set "PYEXE=%~1"
) else (
    echo 跳过依赖不全的解释器: %~1
)
exit /b 0
