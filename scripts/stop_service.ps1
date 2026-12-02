# Double Check(킥보드 다중 탑승 관제) 서비스 중지: 외부 접속 터널과 웹 서버를 끈다.
# 사용: powershell -ExecutionPolicy Bypass -File scripts\stop_service.ps1
Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
Get-CimInstance Win32_Process -Filter "Name='streamlit.exe' OR Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'streamlit' -and $_.CommandLine -match 'app/streamlit_app.py' } |
    ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction Stop } catch {} }
Remove-Item (Join-Path (Split-Path -Parent $PSScriptRoot) "outputs\public_url.txt") -ErrorAction SilentlyContinue
Write-Host "서비스를 중지했습니다."
