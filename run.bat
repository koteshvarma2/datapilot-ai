@echo off
setlocal enabledelayedexpansion
title DataPilot AI Platform Launcher

echo ====================================================================
echo               DATAPILOT AI - ENTERPRISE PLATFORM
echo     Universal Data Analytics, AutoML & Explainable AI
echo ====================================================================
echo.

set "SCRIPT_DIR=%~dp0"
set "BACKEND_DIR=%SCRIPT_DIR%backend"
set "FRONTEND_DIR=%SCRIPT_DIR%frontend"

:: Ensure Node.js is in PATH
if exist "C:\Program Files\nodejs" (
    set "PATH=C:\Program Files\nodejs;!PATH!"
)

:: Check Python
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not found in PATH! Please ensure Python is installed and added to PATH.
    echo.
    pause
    exit /b 1
)

:: Check Node
node --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Node.js is not found! Please check that Node.js is installed at C:\Program Files\nodejs.
    echo.
    pause
    exit /b 1
)

echo [1/3] Launching DataPilot AI Backend (FastAPI on Port 8000)...
start "DataPilot AI - Backend API [Port 8000]" cmd /k "cd /d "%BACKEND_DIR%" && echo Starting FastAPI server... && python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload"

echo [2/3] Launching DataPilot AI Frontend (Vite on Port 3000)...
start "DataPilot AI - Frontend App [Port 3000]" cmd /k "cd /d "%FRONTEND_DIR%" && set "PATH=C:\Program Files\nodejs;!PATH!" && echo Starting Vite Dev Server... && node node_modules\vite\bin\vite.js"

echo.
echo ====================================================================
echo  [READY] DataPilot AI Services are running!
echo  - Frontend Dashboard: http://localhost:3000
echo  - Backend API:        http://localhost:8000
echo  - Swagger API Docs:   http://localhost:8000/docs
echo ====================================================================
echo.
echo [3/3] Opening browser in 4 seconds...
timeout /t 4 /nobreak >nul
start http://localhost:3000

