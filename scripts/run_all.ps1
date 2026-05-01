$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = (Get-Command "python").Source
}
$Npm = (Get-Command "npm.cmd").Source

$BackendOut = Join-Path $LogDir "backend.out.log"
$BackendErr = Join-Path $LogDir "backend.err.log"
$FrontendOut = Join-Path $LogDir "frontend.out.log"
$FrontendErr = Join-Path $LogDir "frontend.err.log"

$Backend = Start-Process `
    -WindowStyle Hidden `
    -FilePath $Python `
    -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8000" `
    -WorkingDirectory $Root `
    -RedirectStandardOutput $BackendOut `
    -RedirectStandardError $BackendErr `
    -PassThru

$Frontend = Start-Process `
    -WindowStyle Hidden `
    -FilePath $Npm `
    -ArgumentList "run","dev","--","--host","127.0.0.1","--port","5173" `
    -WorkingDirectory (Join-Path $Root "frontend") `
    -RedirectStandardOutput $FrontendOut `
    -RedirectStandardError $FrontendErr `
    -PassThru

Write-Host "Backend:  http://127.0.0.1:8000"
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Backend PID:  $($Backend.Id)"
Write-Host "Frontend PID: $($Frontend.Id)"
Write-Host "Logs: $LogDir"
