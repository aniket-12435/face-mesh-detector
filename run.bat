@echo off
echo ========================================
echo    Face Mesh - Real Time Detection
echo ========================================
echo.

cd /d "%~dp0"

echo Starting Face Mesh...h
echo Press Q or ESC in the video window to quit.
echo.

"%~dp0venv\Scripts\python.exe" main.py

echo.
echo Done!
pause
