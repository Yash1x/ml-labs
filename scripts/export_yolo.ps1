# Экспорт YOLO11n в ONNX официальным способом (ultralytics). Один раз; результат — labs-api\models\yolo11n.onnx.
# Ставит ultralytics во временное окружение, чтобы не тащить torch в основной стек.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$tmp = Join-Path $env:TEMP "yolo-export"
if (-not (Test-Path "$tmp\venv\Scripts\python.exe")) { py -3.13 -m venv "$tmp\venv" }
& "$tmp\venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check ultralytics onnx onnxslim
Push-Location $tmp
& "$tmp\venv\Scripts\yolo.exe" export model=yolo11n.pt format=onnx imgsz=640 opset=13
Pop-Location
New-Item -ItemType Directory -Force "$root\labs-api\models" | Out-Null
Copy-Item "$tmp\yolo11n.onnx" "$root\labs-api\models\yolo11n.onnx" -Force
"готово: $root\labs-api\models\yolo11n.onnx"