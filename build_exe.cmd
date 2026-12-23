@echo off
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing .venv. Run: python -m venv .venv ^&^& .venv\Scripts\python -m pip install -e ".[dev,build]"
  exit /b 1
)
"%PY%" -m PyInstaller --noconfirm --clean "%HERE%skywalk.spec"
if errorlevel 1 exit /b %errorlevel%
echo.
echo Built: %HERE%dist\skywalk.exe
