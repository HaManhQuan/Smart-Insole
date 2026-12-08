# ============================================================
# run_local.ps1 — Chạy nhanh Smart Insole KHÔNG cần Docker (để demo / thử trên người)
# ============================================================
#   * Backend FastAPI dùng SQLite (file data/local.db) thay cho PostgreSQL.
#   * Không có InfluxDB: tín hiệu thô chỉ giữ trong RAM của backend trong lúc khám
#     (chẩn đoán vẫn chạy bình thường; mất tín hiệu thô nếu tắt backend).
#   * Frontend chạy bằng Vite dev server (CORS_ORIGINS trong .env phải có http://localhost:5180).
#   * Backend nghe trên mọi card mạng (0.0.0.0) → app điện thoại cùng Wi-Fi gọi được qua IP LAN
#     của laptop (in ra cuối script). Lần đầu Windows Firewall hỏi → cho phép "Private networks".
#
# Chạy (PowerShell, tại thư mục gốc project):
#     powershell -ExecutionPolicy Bypass -File run_local.ps1
# Mở Chrome/Edge: http://localhost:5180
# Dừng: đóng 2 cửa sổ backend / frontend.
# ============================================================

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force (Join-Path $root "data") | Out-Null
$db = (Join-Path $root "data\local.db") -replace '\\', '/'

$backend = @"
`$env:POSTGRES_URL = 'sqlite:///$db'
`$env:INFLUXDB_URL = 'http://127.0.0.1:8086'
`$env:MODEL_PATH   = 'ml/models/v2'
`$env:PYTHONPATH   = 'backend'
`$env:DEBUG        = 'false'
Set-Location '$root'
python -m uvicorn app.main:app --host 0.0.0.0 --port 8100
"@

$frontend = @"
`$env:VITE_API_URL = 'http://localhost:8100/api/v1'
Set-Location '$root\frontend'
if (-not (Test-Path node_modules)) { npm install }
npm run dev
"@

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backend
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontend
Write-Host "Backend : http://localhost:8100/docs"
Write-Host "Giao dien: http://localhost:5180  (mo bang Chrome hoac Edge)"
$lan = Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp -ErrorAction SilentlyContinue |
       Select-Object -ExpandProperty IPAddress
foreach ($ip in $lan) { Write-Host "App dien thoai (cung Wi-Fi): nhap dia chi server  $($ip):8100" }
