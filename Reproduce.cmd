@echo off
setlocal
cd /d "%~dp0"
set "mode=%~1"
if not defined mode set "mode=archive"
where py >nul 2>nul
if errorlevel 1 goto python
py -3.12 -c "import sys; assert sys.maxsize>2**32" >nul 2>nul
if errorlevel 1 goto python
py -3.12 -X utf8 reproduce.py --setup "%mode%"
goto done
:python
python -X utf8 reproduce.py --setup "%mode%"
:done
set "result=%errorlevel%"
if not "%result%"=="0" echo Run failed. See messages above.
if "%~1"=="" pause
exit /b %result%
