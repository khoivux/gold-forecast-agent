# Windows scheduled task that runs 'daily.py run' (no admin rights). Normally called by daily.py,
# which takes time and days from schedule.json.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\daily_task.ps1 [install|remove|status|run] [-Time 13:00] [-Days Tuesday,...]
param(
    [ValidateSet('install', 'remove', 'status', 'run')][string]$Action = 'status',
    [string]$Time = '13:00',
    [string]$Days = 'Tuesday,Wednesday,Thursday,Friday,Saturday'
)
$name = 'GoldAI-DailyRun'
$root = Split-Path $PSScriptRoot -Parent
$script = Join-Path $PSScriptRoot 'daily.py'
# pythonw: no console window
$python = Join-Path $root 'data-pipeline\.venv\Scripts\pythonw.exe'

if ($Action -eq 'install') {
    $act = New-ScheduledTaskAction -Execute $python -Argument "`"$script`" run" -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek ($Days -split ',') -At $Time
    # StartWhenAvailable: run as soon as possible if the machine was off at the scheduled time
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 30) -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
        -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName $name -Action $act -Trigger $trigger -Settings $settings -Force `
        -Description 'Gold AI: update data and forecast' -ErrorAction Stop | Out-Null
} elseif ($Action -eq 'remove') {
    if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction Stop
        "removed $name"
    } else { "task $name is not installed" }
    return
} elseif ($Action -eq 'run') {
    Start-ScheduledTask -TaskName $name -ErrorAction Stop
}

$task = Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
if (-not $task) { "task $name is not installed"; return }
$info = $task | Get-ScheduledTaskInfo
"task      : $name ($($task.State))"
"next run  : $($info.NextRunTime)"
"last run  : $($info.LastRunTime)  result $($info.LastTaskResult)"
