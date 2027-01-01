@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    uv venv --python 3.13 .venv || goto :failed
)
"%PY%" -B -c "import av, cv2, mujoco, numpy" >nul 2>nul
if errorlevel 1 (
    uv pip install --python "%PY%" -r twin\requirements.txt || goto :failed
)
if "%~1"=="" (
    "%PY%" -B -X utf8 -m twin view
) else (
    "%PY%" -B -X utf8 -m twin %*
)
if errorlevel 1 goto :failed
exit /b 0
:failed
if "%~1"=="" pause
exit /b 1
