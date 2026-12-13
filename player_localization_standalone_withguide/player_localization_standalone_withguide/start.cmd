@echo off
setlocal
cd /d "%~dp0"
echo Player localization web lab: http://127.0.0.1:8777
echo Read-only. No desktop GUI. No game input.
if defined PLAYER_LAB_PYTHON (
    "%PLAYER_LAB_PYTHON%" -m player_localization_lab.server %*
    goto finished
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m player_localization_lab.server %*
    goto finished
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -m player_localization_lab.server %*
    goto finished
)
python -m player_localization_lab.server %*
:finished
set "PLAYER_LAB_EXIT=%errorlevel%"
if not "%PLAYER_LAB_EXIT%"=="0" pause
exit /b %PLAYER_LAB_EXIT%
