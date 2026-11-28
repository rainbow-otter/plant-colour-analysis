@echo off
REM Build the Windows .exe. Run from anywhere; paths are resolved relative to
REM this script. Must be run on Windows — PyInstaller doesn't cross-compile.
REM
REM Usage: packaging\build_win.bat
REM Output: dist\PlantColorAnalysis\PlantColorAnalysis.exe

setlocal

set "SCRIPT_DIR=%~dp0"
set "PROJECT_ROOT=%SCRIPT_DIR%.."
cd /d "%PROJECT_ROOT%"

REM Double-clicking a .bat opens it in a NEW window that closes itself the
REM instant the script ends — success or failure — so every exit path below
REM calls `pause` first. Without that, any error flashes by unreadably fast.
REM (Running this from an already-open Command Prompt/PowerShell avoids the
REM issue entirely, since that window doesn't close on its own — but pause
REM makes double-click work too.)

if not exist ".venv\Scripts\activate.bat" (
    if exist ".venv" (
        echo Found a .venv folder, but not .venv\Scripts\activate.bat — this usually
        echo means .venv was copied over from a macOS/Linux machine ^(those use
        echo .venv/bin/activate instead^) and won't work here. Delete it and create
        echo a fresh Windows one:
        echo   rmdir /s /q .venv
    ) else (
        echo No .venv found in %PROJECT_ROOT% — create one first:
    )
    echo   python -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo FAILED to activate .venv — see above.
    pause
    exit /b 1
)

pip install -q -r packaging\requirements-build.txt
if errorlevel 1 (
    echo FAILED: pip install -r packaging\requirements-build.txt — see above.
    pause
    exit /b 1
)

echo Regenerating app icon...
python packaging\generate_icon.py
if errorlevel 1 (
    echo FAILED: generate_icon.py — see above. Build stopped so a broken .exe doesn't get left behind.
    pause
    exit /b 1
)

echo Running PyInstaller...
pyinstaller --noconfirm --clean packaging\plant_analysis.spec
if errorlevel 1 (
    echo FAILED: PyInstaller reported an error above — the .exe in dist\ (if any^) is not usable.
    echo Do not run it; fix the error above and re-run this script.
    pause
    exit /b 1
)

if not exist "dist\PlantColorAnalysis\PlantColorAnalysis.exe" (
    echo FAILED: PyInstaller "succeeded" but dist\PlantColorAnalysis\PlantColorAnalysis.exe wasn't created.
    pause
    exit /b 1
)

echo.
echo Done. Built app: dist\PlantColorAnalysis\PlantColorAnalysis.exe
echo Launch it by double-clicking that .exe, or create a desktop shortcut to it.
pause
