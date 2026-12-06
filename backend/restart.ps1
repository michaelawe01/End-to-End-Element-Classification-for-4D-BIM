# Backend restart helper (Windows). --reload's auto-restart-on-file-change
# doesn't reliably work in this environment (confirmed: the file-watcher
# detects changes and logs "Reloading...", but the old worker process never
# actually gets replaced - verified across two uvicorn versions). Until/
# unless that's root-caused, use this to restart manually after backend
# code changes instead of relying on --reload to pick them up.
#
# Usage: from backend\, run  .\restart.ps1

$ErrorActionPreference = "Stop"

Write-Host "Stopping any existing backend on port 8001..."
$conns = Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue
foreach ($c in $conns) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
# Also sweep any orphaned multiprocessing worker children of this venv's
# python, in case a previous --reload run left one behind.
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "uvicorn app\.main:app" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

Start-Sleep -Seconds 1

Write-Host "Starting backend (venv python -m uvicorn, no --reload)..."
# Explicit venv path, not bare "python" - without venv\Scripts\activate run
# first, "python" on PATH can resolve to an unrelated system install that
# doesn't have this project's dependencies (fastapi, ifcopenshell, ...).
$venvPython = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
Start-Process -FilePath $venvPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--port", "8001" `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Normal

Write-Host "Launched. Check the new window, or curl http://127.0.0.1:8001/api/health"
