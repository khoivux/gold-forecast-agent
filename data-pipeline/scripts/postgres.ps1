# Start / stop / status for the portable PostgreSQL server (localhost:5432).
# Usage: powershell -ExecutionPolicy Bypass -File scripts\postgres.ps1 [start|stop|status]
param([ValidateSet('start', 'stop', 'status')][string]$Action = 'start')

$root = if ($env:PG_PORTABLE_DIR) { $env:PG_PORTABLE_DIR } else { "$env:LOCALAPPDATA\PostgreSQL-portable" }
$pgctl = "$root\pgsql\bin\pg_ctl.exe"
if (-not (Test-Path $pgctl)) { Write-Error "PostgreSQL not found in $root"; exit 1 }

& $pgctl -D "$root\data" status | Out-Null
$running = $LASTEXITCODE -eq 0
if ($Action -eq 'start' -and -not $running) {
    # Start-Process: the server must not hold this console's output handles
    Start-Process $pgctl -ArgumentList "-D `"$root\data`" -l `"$root\server.log`" start" -WindowStyle Hidden
    Start-Sleep -Seconds 4
} elseif ($Action -eq 'stop' -and $running) {
    & $pgctl -D "$root\data" -m fast stop
}
& "$root\pgsql\bin\pg_isready.exe" -h localhost -p 5432
