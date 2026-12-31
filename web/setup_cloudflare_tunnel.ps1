param(
    [string]$Hostname = "stems.danish-khalled.com",
    [string]$ServiceUrl = "http://127.0.0.1:8765",
    [string]$TunnelName = "t3code",
    [string]$ConfigPath = "$env:USERPROFILE\.cloudflared\config.yml",
    [string]$CloudflaredExe = "$env:USERPROFILE\bin\cloudflared.exe"
)

$ErrorActionPreference = 'Stop'

Write-Host "=== Stem Fission Cloudflare Tunnel Setup ==="
Write-Host "Hostname:    $Hostname"
Write-Host "Service URL: $ServiceUrl"
Write-Host "Tunnel:      $TunnelName"
Write-Host "Config file: $ConfigPath"
Write-Host ""
Write-Host "IMPORTANT: Create a Cloudflare Zero Trust Access application for '$Hostname'"
Write-Host "           requiring your email/SSO login BEFORE exposing this route."
Write-Host ""

$confirmAccess = Read-Host "Have you already created the Cloudflare Access policy for $Hostname? (y/N)"
if ($confirmAccess -notin @('y', 'Y', 'yes', 'YES')) {
    Write-Host "Aborted. Create the Cloudflare Access policy first, then re-run this script."
    exit 0
}

if (-not (Test-Path $ConfigPath)) {
    throw "Cloudflare config file not found at $ConfigPath"
}
if (-not (Test-Path $CloudflaredExe)) {
    throw "cloudflared.exe not found at $CloudflaredExe"
}

$content = Get-Content -Path $ConfigPath -Raw
if ($content -match [regex]::Escape($Hostname)) {
    Write-Host "Ingress rule for $Hostname already exists in $ConfigPath (no config edit needed)."
} else {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $backupPath = "$ConfigPath.bak-$stamp"
    Copy-Item -Path $ConfigPath -Destination $backupPath -Force
    Write-Host "Backed up config to: $backupPath"

    $newRule = "  - hostname: $Hostname`r`n    service: $ServiceUrl`r`n"
    $fallbackPattern = '(?m)^(\s*-\s*service:\s*http_status:404\s*)$'
    if ($content -match $fallbackPattern) {
        $updated = [regex]::Replace($content, $fallbackPattern, "$newRule`$1", 1)
    } else {
        $updated = $content.TrimEnd() + "`r`n" + $newRule
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($ConfigPath, $updated, $utf8NoBom)
    Write-Host "Added ingress rule for $Hostname -> $ServiceUrl"
}

Write-Host "`nValidating tunnel config..."
& $CloudflaredExe tunnel ingress validate
if ($LASTEXITCODE -ne 0) {
    throw "cloudflared ingress validation failed."
}

Write-Host "`nRouting DNS for $Hostname to tunnel '$TunnelName'..."
& $CloudflaredExe tunnel route dns $TunnelName $Hostname
if ($LASTEXITCODE -ne 0) {
    throw "cloudflared tunnel route dns failed."
}

Write-Host "`nNOTE: Restarting cloudflared.exe will briefly interrupt code.danish-khalled.com"
Write-Host "      while run-t3code-tunnel.vbs auto-restarts it (~10 seconds)."
$restartNow = Read-Host "Restart cloudflared.exe now to load the new ingress rule? (y/N)"
if ($restartNow -in @('y', 'Y', 'yes', 'YES')) {
    Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue | Stop-Process -Force
    Write-Host "Stopped cloudflared.exe. run-t3code-tunnel.vbs should restart it within ~10 seconds."
} else {
    Write-Host "Skipped restart. Restart cloudflared.exe later to activate $Hostname."
}

Write-Host "`nDone."
