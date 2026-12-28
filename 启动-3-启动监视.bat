@echo off
cd /d "%~dp0stove_guard"
echo ==========================================
echo  Step 3  Run monitor
echo ==========================================
echo  Press q in the window to quit.
echo  Or run on a recorded video:
echo    drag the mp4 file onto this bat
echo.
if "%~1"=="" (
  ".venv\Scripts\python.exe" scripts\run_monitor.py
) else (
  ".venv\Scripts\python.exe" scripts\run_monitor.py --camera "%~1"
)
echo.
pause
