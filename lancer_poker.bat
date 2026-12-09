@echo off
cd /d "%~dp0"

where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw -B "%~dp0poker_analyzer.py"
    exit /b 0
)

where python >nul 2>&1
if %errorlevel%==0 (
    python -B "%~dp0poker_analyzer.py"
    if %errorlevel% neq 0 pause
    exit /b %errorlevel%
)

where py >nul 2>&1
if %errorlevel%==0 (
    start "" pyw -B "%~dp0poker_analyzer.py"
    exit /b 0
)

echo Erreur : Python est introuvable dans le PATH.
pause
exit /b 1
