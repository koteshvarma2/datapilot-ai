@echo off
title Stop DataPilot AI
echo ====================================================================
echo               STOPPING DATAPILOT AI SERVICES
echo ====================================================================
echo.

echo [*] Terminating backend listeners on port 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do (
    taskkill /f /pid %%a >nul 2>&1
    echo     Stopped PID %%a
)

echo [*] Terminating frontend listeners on ports 3000 / 5173...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":3000" ^| findstr "LISTENING"') do (
    taskkill /f /pid %%a >nul 2>&1
    echo     Stopped PID %%a
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":5173" ^| findstr "LISTENING"') do (
    taskkill /f /pid %%a >nul 2>&1
    echo     Stopped PID %%a
)

echo.
echo [DONE] All DataPilot AI processes stopped.
timeout /t 2 >nul

