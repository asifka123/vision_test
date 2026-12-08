@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt || (echo Installation failed & pause & exit /b 1)
) else (
  call .venv\Scripts\activate.bat
)
python main.py
if errorlevel 1 pause
