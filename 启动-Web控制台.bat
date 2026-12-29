@echo off
setlocal
cd /d "%~dp0stove_guard" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  echo Missing stove_guard .venv. See installation guide.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" scripts\open_console.py
if errorlevel 1 pause
