@echo off
cd /d "%~dp0stove_guard"
echo ==========================================
echo  Step 2  Stove zone calibration
echo ==========================================
echo  Click the stove zone and the watching zone.
echo  Or calibrate on a recorded video:
echo    drag the mp4 file onto this bat
echo.
if "%~1"=="" (
  ".venv\Scripts\python.exe" scripts\calibrate_zone.py
) else (
  ".venv\Scripts\python.exe" scripts\calibrate_zone.py --camera "%~1"
)
echo.
pause
