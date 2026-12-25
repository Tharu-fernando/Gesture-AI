@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

echo [GestureVoice] Checking Python 3.12...
set "PY312_EXE="
set "PY312_ARGS="

rem 1. Prefer official Windows Python launcher for exact 3.12
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "PY312_EXE=py"
        set "PY312_ARGS=-3.12"
    )
)

rem 2. Check python on PATH strictly for version 3.12
if not defined PY312_EXE (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
        if not errorlevel 1 set "PY312_EXE=python"
    )
)

rem 3. Check standard Windows user/system Python 3.12 installation paths
if not defined PY312_EXE (
    for %%P in (
        "%LOCALAPPDATA%\Programs\Python312\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        "C:\Python312\python.exe"
        "%ProgramFiles%\Python312\python.exe"
    ) do (
        if not defined PY312_EXE if exist "%%~P" (
            "%%~P" -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
            if not errorlevel 1 set "PY312_EXE=%%~P"
        )
    )
)

if not defined PY312_EXE (
    echo.
    echo [GestureVoice] ERROR: Python 3.12 is required, but was not found on this PC.
    echo   MediaPipe and Vosk require Python 3.12 on Windows.
    echo   Download Python 3.12 from: https://www.python.org/downloads/release/python-31210/
    echo   Check "Add python.exe to PATH" during installation, then run this script again.
    goto :fail
)

rem Compute current requirements.txt SHA-256 hash using certutil (built into Windows)
set "REQ_HASH="
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile "requirements.txt" SHA256 2^>nul') do (
    if not defined REQ_HASH set "REQ_HASH=%%H"
)

set "NEED_VENV=0"
set "NEED_INSTALL=0"

if not exist ".venv\Scripts\python.exe" (
    set "NEED_VENV=1"
    set "NEED_INSTALL=1"
) else (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [GestureVoice] Existing .venv is broken or not Python 3.12 - rebuilding...
        set "NEED_VENV=1"
        set "NEED_INSTALL=1"
    )
)

if "%NEED_VENV%"=="1" (
    if exist ".venv" rmdir /s /q ".venv"
    echo [GestureVoice] Creating Python 3.12 virtual environment...
    "%PY312_EXE%" %PY312_ARGS% -m venv ".venv"
    if errorlevel 1 (
        echo.
        echo [GestureVoice] ERROR: Failed to create virtual environment.
        echo   Close any running GestureVoice windows and check disk space or permissions.
        goto :fail
    )
)

set "STAMP_FILE=.venv\.gv_deps_stamp"
set "SAVED_HASH="
if exist "%STAMP_FILE%" (
    set /p SAVED_HASH=<"%STAMP_FILE%"
) else (
    set "NEED_INSTALL=1"
)
if not "%SAVED_HASH%"=="%REQ_HASH%" (
    set "NEED_INSTALL=1"
)

if "%NEED_INSTALL%"=="1" (
    if exist "%STAMP_FILE%" del /f /q "%STAMP_FILE%"
    echo [GestureVoice] Installing / updating dependencies from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [GestureVoice] ERROR: Failed to install dependencies from requirements.txt.
        echo   Check your internet connection, proxy/firewall, or disk space, then re-run this script.
        goto :fail
    )
    ".venv\Scripts\python.exe" -c "import PySide6, cv2, mediapipe, vosk, sounddevice, numpy, PIL" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo [GestureVoice] ERROR: Dependencies installed but core modules failed to import.
        echo   Run: .venv\Scripts\python.exe -c "import PySide6, cv2, mediapipe, vosk" to see details.
        goto :fail
    )
    >"%STAMP_FILE%" echo %REQ_HASH%
    echo [GestureVoice] Dependencies ready.
)

if /i "%~1"=="--console" (
    ".venv\Scripts\python.exe" main.py
    endlocal & exit /b %ERRORLEVEL%
)

if /i "%~1"=="--check-only" (
    echo [GestureVoice] Environment check passed.
    endlocal & exit /b 0
)

echo [GestureVoice] Starting GestureVoice...
start "" ".venv\Scripts\pythonw.exe" main.py
endlocal & exit /b 0

:fail
echo.
if not defined GESTUREVOICE_NO_PAUSE pause
endlocal & exit /b 1
