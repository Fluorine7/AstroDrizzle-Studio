@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo [1/4] Checking Python environment...
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11-3.13 x64 was not found in PATH.
    echo Please install Python 3.12 x64 from https://www.python.org/downloads/
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
for /f "tokens=1,2 delims=." %%a in ("%PYVER%") do (
    set PYMAJ=%%a
    set PYMIN=%%b
)
echo Detected Python %PYVER%
if %PYMAJ% EQU 3 if %PYMIN% GEQ 14 (
    echo [WARNING] Python %PYVER% detected. PyQt6 / PyInstaller on Windows are most reliable on Python 3.11 - 3.13 x64.
    echo           For zero-hassle Windows x64 binaries, download AstroDrizzle-win64.zip directly from GitHub Releases!
    echo.
)

if exist "build" rmdir /s /q "build"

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
pyinstaller --clean --noconfirm --workpath "%TEMP%\AstroDrizzle_pyi_build" AstroDrizzle.spec
if errorlevel 1 exit /b 1

if exist "dist\AstroDrizzle-win64.zip" del /f /q "dist\AstroDrizzle-win64.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\AstroDrizzle' -DestinationPath 'dist\AstroDrizzle-win64.zip' -Force"

echo.
echo Build complete!
echo   [RUN ONLY THIS EXE]: %CD%\dist\AstroDrizzle\AstroDrizzle.exe
echo   [PORTABLE ZIP]:      %CD%\dist\AstroDrizzle-win64.zip
echo   (Do NOT run anything inside a temporary build folder.)
pause
