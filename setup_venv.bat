@echo off
setlocal
REM ============================================================================
REM  Alternative one-time setup on Windows WITHOUT conda: a plain Python
REM  virtual environment in the .venv folder (Python 3.11 - 3.13 from python.org).
REM  Double-click this file.
REM ============================================================================
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Python was not found. Install it from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" in the installer^) and run this file again.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
echo Installing PyTorch with CUDA 12.8 (NVIDIA GPU) - about 3 GB, please wait ...
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo PyTorch install failed - see the messages above.
  pause
  exit /b 1
)
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package install failed - see the messages above.
  pause
  exit /b 1
)
echo Installing the number-plate reader ...
python -m pip install --no-deps -r requirements-plates.txt
python tests\test_pipeline.py
python scripts\00_check_setup.py
echo.
echo Setup finished. Start the GUI with run_gui.bat
pause
exit /b 0
