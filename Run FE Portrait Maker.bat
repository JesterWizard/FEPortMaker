@echo off
setlocal
rem FE Portrait Maker launcher. Double-click, or drag an AI portrait render onto this file.
cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"
set "VENV_PYW=.venv\Scripts\pythonw.exe"

if exist "%VENV_PY%" goto checkdeps

echo Creating Python virtual environment in .venv ...
where py >nul 2>nul
if errorlevel 1 goto trypython
py -3 -m venv .venv
if not exist "%VENV_PY%" goto trypython
goto venvmade

:trypython
where python >nul 2>nul
if errorlevel 1 goto nopython
python -m venv .venv

:venvmade
if not exist "%VENV_PY%" goto venvfail
if exist ".venv\deps_ok" del ".venv\deps_ok"

:checkdeps
rem deps_ok holds a copy of requirements.txt: a changed list reinstalls automatically
if not exist ".venv\deps_ok" goto installdeps
fc /b requirements.txt ".venv\deps_ok" >nul 2>nul
if not errorlevel 1 goto launch
:installdeps
echo Installing dependencies (first run only) ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto pipfail
copy /y requirements.txt ".venv\deps_ok" >nul

:launch
if not exist "%VENV_PYW%" set "VENV_PYW=%VENV_PY%"
start "" "%VENV_PYW%" "%~dp0fe_app_qt.py" %*
endlocal
exit /b 0

:nopython
echo.
echo ERROR: Python 3 was not found on this computer.
echo Install Python 3.10 or newer from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" during setup), then run this file again.
echo.
pause
exit /b 1

:venvfail
echo.
echo ERROR: Could not create the virtual environment in "%~dp0.venv".
echo.
pause
exit /b 1

:pipfail
echo.
echo ERROR: Installing the required packages failed (see messages above).
echo Check your internet connection and try again.
echo.
pause
exit /b 1
