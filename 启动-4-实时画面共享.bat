@echo off
cd /d "%~dp0stove_guard"
echo ==========================================
echo  Step 4  Publish live frames to disk
echo ==========================================
echo  Writes outputs\live\latest.jpg every 0.5s so
echo  other programs (sandboxed AI) can read the
echo  picture without camera access.
echo  Close this window or press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" scripts\live_frame_publisher.py
echo.
pause
