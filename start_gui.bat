@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "start_gui.pyw"
) else (
    where pyw.exe >nul 2>nul
    if errorlevel 1 (
        start "" pythonw.exe "start_gui.pyw"
    ) else (
        start "" pyw.exe -3 "start_gui.pyw"
    )
)
exit /b
