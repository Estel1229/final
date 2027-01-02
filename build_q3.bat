@echo off
setlocal
cd /d "%~dp0"

set VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" goto :novs

call "%VCVARS%" >nul
if errorlevel 1 goto :novs

if not exist bin mkdir bin

cl /nologo /utf-8 /EHsc /O2 /std:c++17 /MD /wd4996 /wd4244 ^
   /I"D:\openCV\build\include" /I"D:\openCV\build\include\opencv2" ^
   q3_stitching\main.cpp ^
   /link /LIBPATH:"D:\openCV\build\x64\vc16\lib" opencv_world500.lib ^
   /OUT:bin\q3.exe

if errorlevel 1 goto :fail

if not exist bin\opencv_world500.dll (
    copy /Y "D:\openCV\build\x64\vc16\bin\opencv_world500.dll" bin\ >nul
)

echo.
echo [OK] bin\q3.exe is ready.
exit /b 0

:novs
echo [ERROR] Cannot find vcvars64.bat.
exit /b 1

:fail
echo [FAILED] Build error.
exit /b 1
