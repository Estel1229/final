@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist bin\q2.exe goto :noexe

echo Running Q2...
bin\q2.exe
echo.
echo Done. Results in results\q2\
pause
exit /b 0

:noexe
echo [ERROR] bin\q2.exe not found. Run build_q2.bat first.
pause
exit /b 1
