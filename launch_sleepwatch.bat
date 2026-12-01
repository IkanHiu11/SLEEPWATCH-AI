@echo off
setlocal
set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERROR] Python 3.11 virtual environment not found at "%VENV_PY%".
    echo Please create it first using the README instructions:
    echo   py -3.11 -m venv .venv
    pause
    exit /b 1
)

echo Starting SLEEPWATCH AI Dashboard...
"%VENV_PY%" "%ROOT%scripts\run_dashboard.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] SLEEPWATCH AI exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
