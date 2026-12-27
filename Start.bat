@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
where uv >nul 2>&1
if errorlevel 1 goto manual
uv venv --python 3.13 .venv || goto failed
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto failed
:run
".venv\Scripts\python.exe" app.py --open
if errorlevel 1 goto failed
exit /b 0
:manual
echo Follow the Python setup steps in README.md first.
:failed
pause
exit /b 1
