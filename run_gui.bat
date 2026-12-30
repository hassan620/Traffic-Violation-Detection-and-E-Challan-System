@echo off
setlocal
REM ============================================================================
REM  Start the Traffic Violation Detection and E-Challan System GUI on Windows: double-click this file.
REM  Your browser opens http://localhost:8501 . Close this window to stop.
REM  Uses the conda environment "Lane_voilation" (setup_env.bat) or, if that
REM  does not exist, the .venv folder (setup_venv.bat).
REM ============================================================================
cd /d "%~dp0"
set "PYTHONUTF8=1"
call :find_conda
if defined CONDA_ACT call "%CONDA_ACT%" Lane_voilation >nul 2>nul
if /i not "%CONDA_DEFAULT_ENV%"=="Lane_voilation" (
  if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
  ) else (
    echo The Python environment was not found. Run setup_env.bat first ^(or setup_venv.bat^) - see README.md.
    pause
    exit /b 1
  )
)
python -c "import streamlit, streamlit_image_coordinates, ultralytics, cv2" >nul 2>nul
if errorlevel 1 (
  echo Some packages are missing in this environment. Run setup_env.bat ^(or setup_venv.bat^) again.
  pause
  exit /b 1
)
echo Starting the Traffic Violation Detection and E-Challan System GUI ...
echo Your browser opens http://localhost:8501 in a few seconds. Keep this window open - close it to stop the GUI.
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
python -m streamlit run lane_gui.py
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
