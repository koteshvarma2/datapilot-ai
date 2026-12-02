Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host "              DATAPILOT AI - ENTERPRISE PLATFORM" -ForegroundColor Cyan
Write-Host "    Universal Data Analytics, AutoML & Explainable AI" -ForegroundColor White
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host ""

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PATH = "C:\Program Files\nodejs;$env:PATH"

# Check Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Python not found in PATH! Please ensure Python is installed." -ForegroundColor Red
    exit 1
}

# Check Node
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Node.js not found! Please ensure Node is installed at C:\Program Files\nodejs." -ForegroundColor Red
    exit 1
}

Write-Host "[1/3] Starting FastAPI Backend on Port 8000..." -ForegroundColor Green
Start-Process cmd -ArgumentList "/k cd /d `"$ScriptDir\backend`" && python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload"

Write-Host "[2/3] Starting Vite Frontend on Port 3000..." -ForegroundColor Green
Start-Process cmd -ArgumentList "/k set `"PATH=C:\Program Files\nodejs;%PATH%`" && cd /d `"$ScriptDir\frontend`" && node node_modules\vite\bin\vite.js --port 3000"

Write-Host ""
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host " [READY] DataPilot AI Services are running!" -ForegroundColor Green
Write-Host " - Frontend Dashboard: http://localhost:3000" -ForegroundColor Yellow
Write-Host " - Backend API:        http://localhost:8000" -ForegroundColor Yellow
Write-Host " - Swagger API Docs:   http://localhost:8000/docs" -ForegroundColor Yellow
Write-Host "====================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "[3/3] Opening browser in 4 seconds..." -ForegroundColor White
Start-Sleep -Seconds 4
Start-Process "http://localhost:3000"

