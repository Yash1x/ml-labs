# Запуск всех лаб на ноутбуке: Docker → контейнеры → курсовая (Streamlit) → прогрев моделей → браузер.
# Ярлык «ML-лабы — запуск» на рабочем столе вызывает этот скрипт.
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot
$course = Join-Path (Split-Path $root) "tnved-classification"
Write-Host "== ML-лабы: запуск ==" -ForegroundColor Cyan

# 1. Docker Desktop
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Запускаю Docker Desktop..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 3; docker info *> $null; if ($LASTEXITCODE -eq 0) { break } }
}

# 2. Контейнеры (ollama, ollama-embed, rag-postgres, labs-api, speech, open-webui)
Write-Host "Поднимаю контейнеры..."
Push-Location $root
docker compose up -d
Pop-Location

# 3. Курсовая: Streamlit на :8501
$busy = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if (-not $busy -and (Test-Path "$course\.venv\Scripts\streamlit.exe")) {
    Write-Host "Запускаю курсовую (Streamlit)..."
    Start-Process -WindowStyle Hidden -WorkingDirectory $course "$course\.venv\Scripts\streamlit.exe" `
        -ArgumentList "run", "coursework\app.py", "--server.headless", "true", "--server.port", "8501"
}

# 4. Ждём Open WebUI
Write-Host "Жду Open WebUI..."
for ($i = 0; $i -lt 90; $i++) {
    try { Invoke-WebRequest -UseBasicParsing http://localhost:3000/health -TimeoutSec 3 | Out-Null; break } catch { Start-Sleep 2 }
}

# 5. Прогрев: загрузить qwen, bge-m3, Whisper и F5-TTS заранее, чтобы на защите первый ответ не ждал загрузки
Write-Host "Прогреваю модели (около минуты)..."
$json = 'application/json; charset=utf-8'
try {
    $body = '{"model":"lab-voice","stream":false,"messages":[{"role":"user","content":"Что такое переобучение?"}]}'
    Invoke-WebRequest -UseBasicParsing http://localhost:8000/v1/chat/completions -Method Post -ContentType $json `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300 | Out-Null
    $body = '{"input":"Проверка связи."}'
    Invoke-WebRequest -UseBasicParsing http://localhost:9000/v1/audio/speech -Method Post -ContentType $json `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300 | Out-Null
    $body = '{"model":"lab-rag","stream":false,"messages":[{"role":"user","content":"Что такое градиентный спуск?"}]}'
    Invoke-WebRequest -UseBasicParsing http://localhost:8000/v1/chat/completions -Method Post -ContentType $json `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300 | Out-Null
} catch { Write-Host "Прогрев не прошёл до конца: $_" -ForegroundColor Yellow }

Start-Process "http://localhost:3000"
Write-Host "Готово: http://localhost:3000 (курсовая — http://localhost:8501)" -ForegroundColor Green
Start-Sleep 5
