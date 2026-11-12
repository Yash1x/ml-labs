# Полная подготовка RAG-лабы на новой машине (Windows, PowerShell).
# Нужно заранее: Docker Desktop (запущен), Python 3.12, git.
#
# Запуск из папки lab-rag:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
# Скрипт можно запускать повторно: что уже есть — пропускается.
# Первый запуск качает ~5 ГБ (образы Docker + модели), займёт 10–30 минут.

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "ОШИБКА: $msg" -ForegroundColor Red; exit 1 }

Step "1/7 Проверка Docker"
docker info *> $null
if ($LASTEXITCODE -ne 0) { Fail "Docker не отвечает. Запусти Docker Desktop и дождись 'Engine running'." }
$hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasGpu) { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader }
else { Write-Host "NVIDIA GPU не найден — Ollama будет работать на CPU (медленно)." -ForegroundColor Yellow }

function Ensure-Container($name, [string[]]$runArgs) {
    $exists = docker ps -a --filter "name=^$name$" --format "{{.Names}}"
    if ($exists) {
        docker start $name | Out-Null
        Write-Host "$name : уже есть, запущен"
    } else {
        Write-Host "$name : создаю..."
        docker run -d --name $name @runArgs | Out-Null
        if ($LASTEXITCODE -ne 0) { Fail "не удалось создать контейнер $name" }
    }
}

Step "2/7 Контейнеры: ollama, rag-postgres, open-webui"
$ollamaArgs = @("-v", "ollama:/root/.ollama", "-p", "11434:11434", "ollama/ollama")
if ($hasGpu) { $ollamaArgs = @("--gpus=all") + $ollamaArgs }
Ensure-Container "ollama" $ollamaArgs
Ensure-Container "rag-postgres" @(
    "-e", "POSTGRES_DB=ragdb", "-e", "POSTGRES_USER=raguser", "-e", "POSTGRES_PASSWORD=password",
    "-v", "rag-postgres-data:/var/lib/postgresql/data", "-p", "5432:5432",
    "pgvector/pgvector:pg16")
# Open WebUI в облегчённом режиме:
#  - без логина (WEBUI_AUTH=False работает только на чистой установке -> отдельный том open-webui-lab);
#  - выключены фоновые задачи, которые на КАЖДОЕ сообщение делают лишние запросы к LLM
#    (заголовок, теги, подсказки, автодополнение, поисковые запросы), веб-поиск, генерация картинок,
#    код-интерпретатор, OpenAI API;
#  - свои эмбеддинги делает через Ollama (bge-m3), а не грузит отдельную модель SentenceTransformers;
#  - think=false: qwen3.5 отвечает сразу, без длинных «размышлений»;
#  - ENABLE_PERSISTENT_CONFIG=False: всегда берутся эти переменные, а не сохранённое в базе.
# Все переменные — в файле webui.env (там же комментарии).
$webuiArgs = @("-p", "3000:8080", "--add-host=host.docker.internal:host-gateway",
               "--env-file", "$PSScriptRoot\webui.env",
               "-v", "open-webui-lab:/app/backend/data", "--restart", "unless-stopped",
               "ghcr.io/open-webui/open-webui:main")
# Если контейнер open-webui был создан раньше вручную (с логином и тяжёлыми настройками) —
# переименовываем его в open-webui-old, данные не трогаем.
$oldVolume = docker inspect open-webui --format "{{range .Mounts}}{{.Name}}{{end}}" 2>$null
if ($oldVolume -and $oldVolume -ne "open-webui-lab") {
    docker stop open-webui | Out-Null
    docker rename open-webui open-webui-old | Out-Null
    Write-Host "Старый open-webui переименован в open-webui-old (данные сохранены)"
}
Ensure-Container "open-webui" $webuiArgs

Step "3/7 Ожидание Ollama"
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    try { Invoke-RestMethod http://localhost:11434/api/version -TimeoutSec 2 | Out-Null; $ok = $true; break }
    catch { Start-Sleep 2 }
}
if (-not $ok) { Fail "Ollama не поднялась на localhost:11434" }
Write-Host "Ollama готова"

Step "4/7 Модели (qwen3.5:4b ~3.3 ГБ, bge-m3 ~1.2 ГБ, nomic-embed-text ~0.3 ГБ)"
foreach ($model in @("qwen3.5:4b", "bge-m3", "nomic-embed-text")) {
    Write-Host "-> $model"
    docker exec ollama ollama pull $model
    if ($LASTEXITCODE -ne 0) { Fail "не скачалась модель $model" }
}

Step "5/7 PostgreSQL + pgvector: таблица documents"
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
    docker exec rag-postgres pg_isready -U raguser -d ragdb *> $null
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    Start-Sleep 2
}
if (-not $ok) { Fail "PostgreSQL не отвечает" }
Get-Content init_rag.sql -Raw | docker exec -i rag-postgres psql -q -U raguser -d ragdb 2>$null
docker exec rag-postgres psql -U raguser -d ragdb -c "\d documents"

Step "6/7 Python-окружение"
if (-not (Test-Path .venv\Scripts\python.exe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
}
.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "pip install не прошёл" }

Step "7/7 Индексация документов (chunk_size=800, overlap=200) и проверочный вопрос"
.venv\Scripts\python.exe create_rag_lab.py docs 800 200
if ($LASTEXITCODE -ne 0) { Fail "индексация не прошла" }
.venv\Scripts\python.exe -c "from rag_answer_lab import rag_answer; r = rag_answer('Кто предложил метод случайного леса?', 3); print('Ответ:', r['answer']); print(f'Время: {r[""time""]:.1f} c')"

Write-Host "`nГОТОВО. Open WebUI: http://localhost:3000 . Сценарий защиты: DEMO.md" -ForegroundColor Green
