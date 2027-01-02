@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist bin\q3.exe goto :noexe

echo Running Q3...
bin\q3.exe
echo.
echo Done. Results in results\q3\
pause
exit /b 0

:noexe
echo [ERROR] bin\q3.exe not found. Run build_q3.bat first.
pause
exit /b 1
