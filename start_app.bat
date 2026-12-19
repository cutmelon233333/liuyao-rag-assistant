@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "NO_PROXY=127.0.0.1,localhost,::1,%NO_PROXY%"
set "no_proxy=127.0.0.1,localhost,::1,%no_proxy%"
if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY=%ROOT%.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [Error] Python 3.11+ was not found on PATH and .venv does not exist under %ROOT%.
        echo Please install Python 3.11+ and run: pip install .
        pause
        exit /b 1
    )
    set "PY=python"
)
cd /d "%ROOT%"
"%PY%" -m app.main %*
if errorlevel 1 pause
