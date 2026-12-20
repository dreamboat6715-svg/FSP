@echo off
setlocal
cd /d "%~dp0"
echo Starting all four Cert-FSP panels with the full training and evaluation budgets.
echo Progress logs are under runs\full-*\cert_full_1218\robust_revision\results.
call Reproduce.cmd full
set "result=%errorlevel%"
pause
exit /b %result%
