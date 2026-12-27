@echo off
setlocal
REM ============================================================================
REM  Share the GUI running on THIS laptop through a public ngrok link (free).
REM  One-time setup (Command Prompt):
REM     winget install ngrok.ngrok
REM     ngrok config add-authtoken YOUR_TOKEN        (token: https://dashboard.ngrok.com/get-started/your-authtoken)
REM  Optional fixed link: set NGROK_DOMAIN=your-name.ngrok-free.dev  (ngrok dashboard > Domains) before running.
REM  Then double-click this file. Keep the laptop on, awake and online while presenting.
REM ============================================================================
cd /d "%~dp0"
where ngrok >nul 2>nul
if errorlevel 1 (
  echo ngrok is not installed. Run:  winget install ngrok.ngrok   then open a NEW Command Prompt.
  pause
  exit /b 1
)
echo Starting the GUI in a second window ...
start "WLD GUI" cmd /k run_gui.bat
echo Waiting 15 seconds for the GUI to start ...
timeout /t 15 /nobreak >nul
if defined NGROK_DOMAIN (
  ngrok http --url=https://%NGROK_DOMAIN% 8501
) else (
  ngrok http 8501
)
pause
