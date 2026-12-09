@echo off

title Lancement Casino Analyzer Suite

cd /d "%~dp0"

:: Tente de lancer avec pythonw (masque la console)

where pythonw >nul 2>&1

if %errorlevel%==0 (

    start "" pythonw "%~dp0main_launcher.py"

    exit /b 0

)

:: Fallback sur python standard si pythonw n'est pas trouvé

where python >nul 2>&1

if %errorlevel%==0 (

    start "" python "%~dp0main_launcher.py"

    exit /b 0

)

:: Fallback sur le lanceur 'py' de Windows

where py >nul 2>&1

if %errorlevel%==0 (

    start "" pyw "%~dp0main_launcher.py"

    exit /b 0

)

echo Erreur : Python est introuvable dans le PATH système.

echo Veuillez installer Python en cochant la case "Add Python to PATH".

pause

exit /b 1