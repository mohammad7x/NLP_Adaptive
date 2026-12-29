@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

rem Validate PORT strictly as integer in 1..65535 with no leading zeros
echo %PORT%| findstr /R "^[1-9][0-9]*$" >nul 2>&1
if errorlevel 1 goto bad_port
if not "%PORT:~5,1%"=="" goto bad_port
if %PORT% GTR 65535 goto bad_port

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found: %CD%\%PYTHON_EXE%
    echo Create .venv and install requirements before running this script.
    pause
    exit /b 1
)

rem Saved-first verified configuration
set "HF_HUB_OFFLINE=1"
set "CORPUS_PATH=data/nfcorpus/corpus.jsonl"
set "ROUTER_PATH=models/bert_router"
set "RERANKER_BACKEND=cross-encoder"
set "RERANKER_FP16=1"
set "RERANKER_BATCH_SIZE=16"
set "DEVICE=cuda"

set "URL=http://127.0.0.1:%PORT%/ui/"
set "PROBE_URL=http://127.0.0.1:%PORT%/api/ui/artifacts"

rem Check whether 127.0.0.1:PORT can actually be bound (catches WinError 10048 before loading BERT)
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, %PORT%); $l.Server.ExclusiveAddressUse = $true; $l.Start(); $l.Stop(); exit 0 } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Port %PORT% is already in use or cannot be bound.
    echo Run on another port: .\run_ui.bat 8001
    pause
    exit /b 1
)

echo ============================================================
echo   Adaptive Re-Ranking GUI - Saved-First + Live Telemetry
echo   URL: %URL%
echo   Router: %ROUTER_PATH%   Backend: %RERANKER_BACKEND%   FP16: %RERANKER_FP16%
echo   Press Ctrl+C to stop the server.
echo ============================================================

rem Poll artifacts endpoint up to ~120s and open browser once HTTP 200
if "%NO_BROWSER%"=="" (
    start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i=0; $i -lt 240; $i++) { Start-Sleep -Milliseconds 500; try { $r = Invoke-WebRequest -Uri '%PROBE_URL%' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process '%URL%'; exit 0 } } catch {} }; exit 0"
)

"%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Server exited with code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

exit /b 0

:bad_port
echo [ERROR] Invalid port: "%PORT%"
echo Port must be an integer between 1 and 65535 with no leading zeros.
pause
exit /b 1
