@echo off
cd /d "%~dp0"

where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw "%~dp0blackjack_analyzer.py"
    exit /b 0
)

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0blackjack_analyzer.py"
    if %errorlevel% neq 0 pause
    exit /b %errorlevel%
)

where py >nul 2>&1
if %errorlevel%==0 (
    start "" pyw "%~dp0blackjack_analyzer.py"
    exit /b 0
)

echo Erreur : Python est introuvable dans le PATH.
pause
exit /b 1
