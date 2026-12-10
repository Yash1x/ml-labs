# Остановить все лабы (контейнеры и Streamlit), чтобы не грузили ноутбук.
$root = Split-Path $PSScriptRoot
Push-Location $root
docker compose stop
Pop-Location
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "streamlit" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Host "Лабы остановлены." -ForegroundColor Green
Start-Sleep 3
