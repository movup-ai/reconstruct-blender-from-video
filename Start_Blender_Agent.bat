@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Blender Agent - keep this window open
set PYTHONIOENCODING=utf-8
set "TORCH_HOME=%~dp0models\torch_home"
rem A copied folder (another drive or PC): point the Python environments at the Pythons bundled in downloads\python
set "BASEPY="
for /d %%P in ("downloads\python\cpython-3.13.*-windows-x86_64-none") do if exist "%%P\python.exe" set "BASEPY=%%P\python.exe"
if defined BASEPY "%BASEPY%" agent\portable.py
if not exist ".venv\Scripts\python.exe" (
  echo First start: setting up ^(one time, needs internet^)...
  call "%~dp0Setup.bat" /auto
  if not exist ".venv\Scripts\python.exe" (echo Setup did not finish - see the messages above. & pause & exit /b 1)
)
:run
".venv\Scripts\python.exe" -m agent %*
set RC=%ERRORLEVEL%
if "%RC%"=="0" exit /b 0
if "%RC%"=="3" exit /b 0
echo.
echo Blender Agent stopped unexpectedly (code %RC%) - restarting in 5 seconds. Close this window to stop.
echo Details: logs\agent.log
timeout /t 5 /nobreak >nul
goto run
