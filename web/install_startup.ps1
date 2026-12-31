param(
    [string]$TaskName = "StemFission-Web"
)

$ErrorActionPreference = 'Stop'

$WebDir = $PSScriptRoot
$VbsPath = Join-Path $WebDir "run_web_hidden.vbs"
if (-not (Test-Path $VbsPath)) {
    throw "Hidden launcher not found at $VbsPath"
}

$StartupFolder = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $StartupFolder "$TaskName.lnk"
$WscriptArgs = "`"$VbsPath`""
$UserId = "$env:USERDOMAIN\$env:USERNAME"

Write-Host "Installing auto-start for Stem Fission Web UI..."
Write-Host "Launcher: $VbsPath"

$installedViaTask = $false
try {
    $action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument $WscriptArgs
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $UserId
    $trigger.Delay = "PT20S"
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
        -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId $UserId -LogonType Interactive -RunLevel Limited

    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Principal $principal `
        -Force | Out-Null

    if (Test-Path $ShortcutPath) {
        Remove-Item $ShortcutPath -Force -ErrorAction SilentlyContinue
    }
    $installedViaTask = $true
    Write-Host "Registered Scheduled Task '$TaskName' (AtLogOn for $UserId, 20s delay)."
} catch {
    Write-Warning "Could not register Scheduled Task ($($_.Exception.Message)). Falling back to Startup folder shortcut."
    $wsh = New-Object -ComObject WScript.Shell
    $shortcut = $wsh.CreateShortcut($ShortcutPath)
    $shortcut.TargetPath = "wscript.exe"
    $shortcut.Arguments = $WscriptArgs
    $shortcut.WorkingDirectory = (Split-Path -Parent $WebDir)
    $shortcut.Description = "Start Stem Fission Web UI silently in the background"
    $shortcut.Save()
    Write-Host "Created Startup shortcut: $ShortcutPath"
}

if ($installedViaTask) {
    Write-Output "METHOD=TASK"
} else {
    Write-Output "METHOD=SHORTCUT"
}
