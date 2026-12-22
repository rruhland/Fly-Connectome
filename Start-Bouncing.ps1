param([switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$logs = Join-Path $PSScriptRoot "runs\bridge"
$port = if ($env:BOUNCE_MONITOR_PORT) { $env:BOUNCE_MONITOR_PORT } else { "8790" }
if ($port -notin @("8788", "8789", "8790")) { throw "Choose local monitor port 8788, 8789 or 8790" }
$address = "http://127.0.0.1:$port/"
$logs = Join-Path $logs $port
function Test-BouncingMonitor {
    try {
        $page = Invoke-WebRequest $address -UseBasicParsing -TimeoutSec 2
        return $page.Content.Contains("<title>Ball monitor")
    } catch { return $false }
}
if (!(Test-BouncingMonitor)) {
    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    $process = Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList "-m", "scripts.bouncing.server" -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$logs\server.log" -RedirectStandardError "$logs\error.log" -PassThru
    for ($i=0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 300
        if ($process.HasExited) { throw (Get-Content "$logs\error.log" -Raw) }
        if (Test-BouncingMonitor) { break }
    }
    if (!(Test-BouncingMonitor)) { throw "Monitor did not start. See $logs\error.log" }
}
Write-Output $address
if (!$NoBrowser) { Start-Process $address }
