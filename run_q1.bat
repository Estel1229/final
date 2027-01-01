@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist bin\q1.exe goto :noexe

echo Running Q1...
bin\q1.exe
echo.
echo Done. Results in results\q1\
pause
exit /b 0

:noexe
echo [ERROR] bin\q1.exe not found. Run build_q1.bat first.
pause
exit /b 1
