@echo off
REM Make the setup file for Windows from dist\DiGiTerra, which build\build_windows.bat writes.
REM Needs Inno Setup 6 (https://jrsoftware.org/isinfo.php). ISCC names another ISCC.exe.

cd /d "%~dp0.."

if not exist "dist\DiGiTerra\DiGiTerra.exe" (
    echo dist\DiGiTerra has no application. Run build\build_windows.bat first.
    exit /b 1
)

if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC (
    echo Inno Setup 6 was not found. Install it from https://jrsoftware.org/isinfo.php
    exit /b 1
)

set "VERSION="
for /f "tokens=2 delims== " %%v in ('findstr /b /c:"version = " pyproject.toml') do set "VERSION=%%~v"
if not defined VERSION (
    echo The version was not found in pyproject.toml.
    exit /b 1
)

"%ISCC%" /Qp "/DAppVersion=%VERSION%" build\windows_setup.iss
if errorlevel 1 exit /b 1

echo.
echo Build successful: dist\DiGiTerra-%VERSION%-Windows-Setup.exe
