@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo [1/4] Checking Python environment...
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ x64 was not found in PATH.
    echo Please install Python for Windows x64 from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv-win64\Scripts\python.exe" (
    echo [2/4] Creating build venv .venv-win64...
    python -m venv .venv-win64
    if errorlevel 1 exit /b 1
)

call ".venv-win64\Scripts\activate.bat"
echo [3/4] Installing dependencies (NumPy, Pillow, PyQt6, PyInstaller)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo [4/4] Building AstroDrizzle Windows x64 standalone bundle...
pyinstaller --clean --noconfirm AstroDrizzle.spec
if errorlevel 1 exit /b 1

if exist "dist\AstroDrizzle-win64.zip" del /f /q "dist\AstroDrizzle-win64.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\AstroDrizzle\*' -DestinationPath 'dist\AstroDrizzle-win64.zip'"

echo.
echo Build complete:
echo   Folder: %CD%\dist\AstroDrizzle\AstroDrizzle.exe
echo   ZIP:    %CD%\dist\AstroDrizzle-win64.zip
pause
