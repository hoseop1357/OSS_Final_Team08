# Double Check(킥보드 다중 탑승 관제) 서비스 시작: 웹 서버(Streamlit) + 외부 접속 터널(Cloudflare quick tunnel)
# 사용: powershell -ExecutionPolicy Bypass -File scripts\start_service.ps1 [-NoTunnel]
# 외부 주소는 실행할 때마다 바뀌며 outputs\public_url.txt에 적힌다(고정 주소는 Cloudflare 계정·도메인 필요).
# 접근은 비밀 링크(?key=...)로만 된다. 실행할 때마다 새 키를 만들어 이전 링크를 막는다(-KeepKey면 기존 키 유지).
param([switch]$NoTunnel, [switch]$KeepKey, [int]$Port = 8501)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force logs, outputs | Out-Null

$KeyFile = "outputs\access_key.txt"
if ($KeepKey -and (Test-Path $KeyFile)) {
    $Key = (Get-Content $KeyFile -Raw).Trim()
} else {
    $Key = (& "$Root\.venv\Scripts\python.exe" -m app.auth).Trim()
}
Write-Host "내부 접속 링크: http://localhost:$Port/?key=$Key"

function Test-Port([int]$p) {
    try { (Invoke-WebRequest "http://localhost:$p" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $false }
}

if (Test-Port $Port) {
    Write-Host "웹 서버가 이미 실행 중입니다: http://localhost:$Port"
} else {
    Start-Process -FilePath "$Root\.venv\Scripts\streamlit.exe" -ArgumentList "run", "app/streamlit_app.py", "--server.port", "$Port" `
        -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput logs\streamlit.out.log -RedirectStandardError logs\streamlit.err.log
    for ($i = 0; $i -lt 30 -and -not (Test-Port $Port); $i++) { Start-Sleep -Seconds 1 }
    if (-not (Test-Port $Port)) { throw "웹 서버가 뜨지 않았습니다. logs\streamlit.err.log를 확인하세요." }
    Write-Host "웹 서버 시작: http://localhost:$Port"
}

if ($NoTunnel) { return }

$cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cf) {
    $cf = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe",
            "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cf) { throw "cloudflared가 없습니다: winget install --id Cloudflare.cloudflared" }

if (Get-Process cloudflared -ErrorAction SilentlyContinue) {
    $base = (Get-Content outputs\public_url.txt -ErrorAction SilentlyContinue | Select-Object -First 1) -replace '/?\?key=.*$', ''
    if ($base) { Set-Content outputs\public_url.txt "$base/?key=$Key" -Encoding utf8 }
    Write-Host "터널이 이미 실행 중입니다. 외부 접속 링크: $base/?key=$Key"
    return
}
Remove-Item logs\tunnel.err.log, logs\tunnel.out.log -ErrorAction SilentlyContinue
# cloudflared는 주소를 표준 오류로 출력한다(--logfile만 쓰면 주소 줄이 늦게 남거나 빠지는 경우가 있었다)
$proc = Start-Process -FilePath $cf -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://localhost:$Port" `
    -RedirectStandardError logs\tunnel.err.log -RedirectStandardOutput logs\tunnel.out.log -WindowStyle Hidden -PassThru
$url = $null
for ($i = 0; $i -lt 90 -and -not $url -and -not $proc.HasExited; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path logs\tunnel.err.log) {
        $m = Select-String -Path logs\tunnel.err.log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
    }
}
if (-not $url) { throw "터널 주소를 받지 못했습니다. logs\tunnel.err.log를 확인하세요." }
Set-Content outputs\public_url.txt "$url/?key=$Key" -Encoding utf8
Write-Host "외부 접속 링크: $url/?key=$Key"
