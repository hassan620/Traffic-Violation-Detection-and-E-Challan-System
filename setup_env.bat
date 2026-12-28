@echo off
setlocal
REM ============================================================================
REM  One-time setup on Windows (conda): creates the conda environment
REM  "Lane_voilation" from environment.yml and runs the self-test.
REM  Needs Miniconda or Anaconda. Double-click this file.
REM ============================================================================
cd /d "%~dp0"
set "PYTHONUTF8=1"
call :find_conda
if not defined CONDA_ACT (
  echo Miniconda / Anaconda was not found.
  echo Install Miniconda from https://www.anaconda.com/download/success and run this file again,
  echo or use setup_venv.bat for a plain Python virtual environment instead.
  pause
  exit /b 1
)
call "%CONDA_ACT%"
call conda env list | findstr /i /b /c:"Lane_voilation " >nul
if errorlevel 1 (
  echo Creating the conda environment Lane_voilation - this downloads about 3 GB, please wait ...
  call conda env create -f environment.yml
) else (
  echo Updating the existing conda environment Lane_voilation ...
  call conda env update -n Lane_voilation -f environment.yml
)
if errorlevel 1 (
  echo Setup failed - see the messages above.
  pause
  exit /b 1
)
call conda activate Lane_voilation
echo Installing the number-plate reader ...
python -m pip install --no-deps -r requirements-plates.txt
python tests\test_pipeline.py
python scripts\00_check_setup.py
echo.
echo Setup finished. Start the GUI with run_gui.bat
pause
exit /b 0

:find_conda
REM Finds Miniconda/Anaconda: the open Anaconda Prompt first, then the usual install folders.
set "CONDA_ACT="
if defined CONDA_EXE for %%E in ("%CONDA_EXE%") do if exist "%%~dpEactivate.bat" set "CONDA_ACT=%%~dpEactivate.bat"
if defined CONDA_ACT exit /b 0
for %%P in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniconda3" "C:\anaconda3" "D:\miniconda3" "D:\anaconda3") do (
  if not defined CONDA_ACT if exist "%%~P\Scripts\activate.bat" set "CONDA_ACT=%%~P\Scripts\activate.bat"
)
exit /b 0
