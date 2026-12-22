@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py.exe >nul 2>nul
if errorlevel 1 (
    echo Install 64-bit Python 3.12 with the Python Launcher first.
    pause
    exit /b 1
)
py -3.12 -B -X utf8 run_fair20.py verify
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" echo Execution failed. See the message above.
pause
exit /b %RC%
