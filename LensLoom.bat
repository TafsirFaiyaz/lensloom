@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "%~dp0LensLoom.pyw"
) else (
    echo [LensLoom] Virtual environment not found. Run setup from README.md first.
    pause
)
