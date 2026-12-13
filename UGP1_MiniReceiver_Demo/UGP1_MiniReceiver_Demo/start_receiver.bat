@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
title UGP1 Secure IPC Mini Receiver

if not exist "mini_receiver.py" (
    echo [ERROR] mini_receiver.py not found! Please extract the entire ZIP archive first.
    pause
    exit /b 1
)

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python -B mini_receiver.py %*
    goto :check_exit
)

where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -3 -B mini_receiver.py %*
    goto :check_exit
)

for %%V in (313 312 311 310) do (
    if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
        "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" -B mini_receiver.py %*
        goto :check_exit
    )
    if exist "%ProgramFiles%\Python%%V\python.exe" (
        "%ProgramFiles%\Python%%V\python.exe" -B mini_receiver.py %*
        goto :check_exit
    )
)

echo [ERROR] Python 3.10+ not found in PATH.
pause
exit /b 1

:check_exit
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Mini Receiver exited with code %EXIT_CODE%.
    pause
)
