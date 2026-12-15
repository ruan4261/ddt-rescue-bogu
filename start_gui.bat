@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m rescue_bogu.gui
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m rescue_bogu.gui
    ) else (
        python -m rescue_bogu.gui
    )
)

if errorlevel 1 (
    echo.
    echo Failed to start the Rescue Bogu control panel.
    echo Check that Python and the project dependencies are installed.
    pause
)
