@echo off
cd /d "%~dp0stove_guard"
echo ==========================================
echo  Step 1  Camera self-check
echo ==========================================
echo.
".venv\Scripts\python.exe" scripts\probe_camera.py
echo.
pause
