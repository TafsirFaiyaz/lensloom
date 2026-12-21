@echo off
setlocal
cd /d "%~dp0"
echo ==================================================================
echo   LensLoom v1.0.0 - 100%% Local Privacy-First Desktop App Setup
echo ==================================================================
echo.

where uv >nul 2>nul
if %errorlevel%==0 (
    echo [1/4] Creating Python 3.11 virtual environment via uv...
    uv venv .venv --python 3.11
    if errorlevel 1 goto :fail
    echo [2/4] Installing CUDA 12.4 PyTorch ^(for NVIDIA GPUs^)...
    uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 goto :fail
    echo [3/4] Installing LensLoom offline dependencies ^& restoring onnxruntime-gpu...
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    if errorlevel 1 goto :fail
    uv pip uninstall --python .venv\Scripts\python.exe onnxruntime >nul 2>nul
    uv pip install --python .venv\Scripts\python.exe --reinstall-package onnxruntime-gpu onnxruntime-gpu
    if errorlevel 1 goto :fail
) else (
    echo [1/4] Creating virtual environment via Python 3.11...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Could not find uv or Python 3.11. Please install uv ^(https://docs.astral.sh/uv/^) or Python 3.11.
        goto :fail
    )
    echo [2/4] Installing CUDA 12.4 PyTorch...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 goto :fail
    echo [3/4] Installing LensLoom offline dependencies ^& restoring onnxruntime-gpu...
    .venv\Scripts\pip.exe install -r requirements.txt
    if errorlevel 1 goto :fail
    .venv\Scripts\pip.exe uninstall -y onnxruntime >nul 2>nul
    .venv\Scripts\pip.exe install --force-reinstall --no-deps onnxruntime-gpu
    if errorlevel 1 goto :fail
)

echo [4/4] Generating app icon and Windows Start Menu shortcut...
.venv\Scripts\python.exe scripts\create_shortcut.py --start-menu
if errorlevel 1 goto :fail

echo.
echo ==================================================================
echo   Setup complete! Launch LensLoom anytime via LensLoom.bat or
echo   from the Windows Start Menu.
echo   Optional ^(Pass 3 VLM^): install Ollama ^& run: ollama pull qwen2.5vl:3b
echo ==================================================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup encountered an error. Check the output above.
pause
exit /b 1
