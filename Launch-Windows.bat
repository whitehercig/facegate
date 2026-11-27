@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "MPLCONFIGDIR=%CD%\.venv\matplotlib"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -c "import struct; assert struct.calcsize('P') == 8" || goto :python_required
    py -3.12 -m venv .venv || goto :failed
)
fc /b requirements.txt ".venv\installed-requirements.txt" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install --only-binary=:all: --disable-pip-version-check -r requirements.txt || goto :failed
    copy /y requirements.txt ".venv\installed-requirements.txt" >nul || goto :failed
)
".venv\Scripts\python.exe" -m facegate.assets || goto :failed
".venv\Scripts\python.exe" main.py || goto :failed
popd
exit /b 0

:python_required
echo Install Python 3.12 x64 with the Python launcher, then run this file again.
:failed
pause
popd
exit /b 1
