@echo off
setlocal EnableDelayedExpansion
REM ---------------------------------------------------------------------------
REM  setup.bat - prepare this machine to run the broadcast diarization pipeline
REM
REM  Double-click it, or run it from a terminal in the project folder.
REM  Safe to run again: it reuses what is already there.
REM
REM    1. finds Python 3.11-3.13
REM    2. creates a virtual environment in .venv
REM    3. installs requirements.txt into it
REM    4. installs the Chromium browser used by extract.py
REM    5. creates data\input, data\output and logs
REM    6. creates .env from .env.example if there is none (you fill in the keys)
REM    7. checks that everything imports
REM ---------------------------------------------------------------------------

cd /d "%~dp0"
echo.
echo === Broadcast diarization setup ===
echo Project folder: %CD%
echo.

REM --- 1. Python ---------------------------------------------------------------
REM torch 2.7.1 has wheels for Python 3.11-3.13 only, so look for one of those.
set "PY="
for %%V in (3.13 3.12 3.11) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.11, 3.12 or 3.13 was not found.
    echo         Install it, then run setup.bat again:
    echo           winget install --id Python.Python.3.13
    echo         or download it from https://www.python.org/downloads/
    echo         ^(tick "Add python.exe to PATH" in the installer^)
    goto :fail
)
for /f "delims=" %%I in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%I"
echo [1/7] Using Python %PYVER% (%PY%)

REM --- 2. Virtual environment -------------------------------------------------
if exist ".venv\Scripts\python.exe" (
    echo [2/7] Reusing the existing virtual environment .venv
) else (
    echo [2/7] Creating a virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create .venv
        goto :fail
    )
)
set "VPY=%CD%\.venv\Scripts\python.exe"

REM --- 3. Packages ------------------------------------------------------------
echo [3/7] Installing packages from requirements.txt
echo       The first run downloads about 1 GB, mostly torch; this can take a while.
"%VPY%" -m pip install --upgrade pip --quiet
if errorlevel 1 (
    echo [ERROR] Could not upgrade pip
    goto :fail
)
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package install failed, see the messages above
    goto :fail
)

REM --- 4. Chromium for extract.py --------------------------------------------
echo [4/7] Installing the Chromium browser for extract.py ...
"%VPY%" -m playwright install chromium
if errorlevel 1 (
    echo [ERROR] Chromium install failed
    goto :fail
)

REM --- 5. Folders -------------------------------------------------------------
echo [5/7] Creating data\input, data\output and logs
for %%D in (data\input data\output logs) do if not exist "%%D" mkdir "%%D"

REM --- 6. .env ----------------------------------------------------------------
set "NEW_ENV="
if exist ".env" (
    echo [6/7] .env already exists, left unchanged
) else (
    if exist ".env.example" (
        echo [6/7] Creating .env from .env.example
        copy /y ".env.example" ".env" >nul
    ) else (
        echo [6/7] Creating a .env template
        (
            echo GOOGLE_API_KEY=
            echo GEMINI_MODEL=gemini-3.1-flash-lite
            echo CM_USERNAME=
            echo CM_PASSWORD=
        ) > ".env"
    )
    set "NEW_ENV=1"
)

REM --- 7. Check ---------------------------------------------------------------
echo [7/7] Checking the installation ...
"%VPY%" -c "import pandas, openpyxl, yaml, dotenv, colorlog, tqdm, google.genai, torch, transformers, deepmultilingualpunctuation, playwright; print('      all packages import')"
if errorlevel 1 (
    echo [ERROR] Some packages do not import
    goto :fail
)
"%VPY%" -c "import os, dotenv; dotenv.load_dotenv('.env'); m=[k for k in ('GOOGLE_API_KEY','CM_USERNAME','CM_PASSWORD') if not os.getenv(k)]; print('      .env: ' + ('all keys set' if not m else 'still empty: ' + ', '.join(m)))"

echo.
echo === Setup complete ===
echo.
if defined NEW_ENV (
    echo NEXT: open .env and fill in GOOGLE_API_KEY, plus CM_USERNAME and CM_PASSWORD for extract.py:
    echo     notepad .env
    echo.
)
echo To run, activate the environment in your terminal first:
echo     PowerShell:      .venv\Scripts\Activate.ps1
echo     Command Prompt:  .venv\Scripts\activate.bat
echo then, for example:
echo     python main.py --filename critical_mention_2026-12-11
echo     python extract.py --dry_run
echo.
if not defined SETUP_NO_PAUSE pause
exit /b 0

:fail
echo.
echo Setup did not finish. Fix the error above and run setup.bat again.
if not defined SETUP_NO_PAUSE pause
exit /b 1
