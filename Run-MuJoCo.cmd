@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install the simulation environment first. See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" simulate.py
if errorlevel 1 pause
