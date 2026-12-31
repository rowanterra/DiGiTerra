@echo off
REM Build script for Windows
REM This script builds DiGiTerra as a Windows executable
REM Run this script from the project root directory

echo Building DiGiTerra for Windows...
echo.

REM Change to project root if running from build directory
if exist "..\desktop_app.py" (
    cd ..
)

REM The build uses the Python of the project environment, .venv\Scripts\python.exe,
REM which the README install steps make. DIGITERRA_PYTHON names another Python.
REM A bare "python" can be a newer system Python without the DiGiTerra packages.
set "PY=.venv\Scripts\python.exe"
if defined DIGITERRA_PYTHON set "PY=%DIGITERRA_PYTHON%"
if not exist "%PY%" (
    echo The Python of the project environment was not found at %PY%.
    echo Make the environment with the README steps:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\python -m pip install -r requirements.txt
    echo Or set DIGITERRA_PYTHON to a Python 3.11, 3.12, or 3.13 that has the packages.
    pause
    exit /b 1
)

"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)) else 1)"
if errorlevel 1 (
    echo %PY% is not Python 3.11, 3.12, or 3.13. DiGiTerra builds on these three versions.
    pause
    exit /b 1
)

"%PY%" -c "import flask, sklearn, shap, webview" 2>nul
if errorlevel 1 (
    echo %PY% does not have the DiGiTerra packages. Install them first:
    echo   "%PY%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

REM Check if PyInstaller is installed
"%PY%" -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo PyInstaller is not installed. Installing...
    "%PY%" -m pip install pyinstaller
)

REM Build the executable
echo.
echo Running PyInstaller...
"%PY%" -m PyInstaller --noconfirm build\DiGiTerra_Windows.spec

if errorlevel 1 (
    echo.
    echo Build failed! Check the output above for errors.
    pause
    exit /b 1
)

echo.
echo Build successful!
echo The executable is located in: dist\DiGiTerra\
echo.
echo build\build_windows_setup.bat makes the setup file for distribution.
echo.
pause
