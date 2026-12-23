@echo off
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if exist "%PY%" (
  "%PY%" -m skywalk %*
) else (
  python -m skywalk %*
)
