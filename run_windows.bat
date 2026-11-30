@echo off
REM One-click local run for Windows: venv, install, tests, start, open browser.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY (
  echo Python was not found. Install Python 3.11+ from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH". Then run this file again.
  pause & exit /b 1
)
if not exist .venv (%PY% -m venv .venv || (echo Could not create venv & pause & exit /b 1))
call .venv\Scripts\activate.bat
echo === Installing packages (first run takes a few minutes) ===
python -m pip install --upgrade pip >nul
pip install -r requirements-dev.txt || (echo Install failed & pause & exit /b 1)
if not exist .env copy .env.example .env >nul
echo === Running tests ===
pytest -q || (echo Tests failed - see above & pause & exit /b 1)
echo.
echo === Starting OmniDesk at http://127.0.0.1:7860 ===
echo Add free API keys to the .env file to enable AI answers (optional).
echo Press Ctrl+C to stop.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:7860"
uvicorn app.main:app --host 127.0.0.1 --port 7860
pause
