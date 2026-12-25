# 🦶 Smart Insole — Hệ thống phát hiện Parkinson qua lót giày thông minh

Hệ thống thu thập dữ liệu áp lực bàn chân (4× FSR402) qua BLE từ ESP32C3, phân tích bằng mô hình ghép (CNN 1D + mô hình đặc trưng nhịp bước) ở mức phiên khám, và hiển thị kết quả sàng lọc trên giao diện web tại phòng khám.

---

## Kiến trúc hệ thống

```
[ESP32C3 + 4× FSR] ──BLE──► [Trình duyệt bác sĩ]
                                      │
                              Web Bluetooth API
                                      │
                              [React Frontend]
                                      │
                              WebSocket / REST
                                      │
                           ┌─── [FastAPI Backend] ───┐
                           │                         │
                      [PostgreSQL]             [InfluxDB]
                    patients, sessions        sensor time-series
                           │
                 [Mô hình v2: CNN + đặc trưng nhịp bước]
                    quyết định mức phiên
```

| Thành phần | Công nghệ |
|---|---|
| Firmware | Arduino (Seeed XIAO ESP32C3), NimBLE, ADS1115 |
| Backend | FastAPI, SQLAlchemy, InfluxDB client, TensorFlow |
| Frontend | React 18, Vite, Chart.js, Web Bluetooth API |
| ML | TensorFlow/Keras (CNN 1D), scikit-learn, Optuna, scipy |
| Infra | Docker Compose, Nginx, PostgreSQL 16, InfluxDB 2.7 |

---

## Yêu cầu

- Docker & Docker Compose
- Python 3.10 hoặc 3.11 (nếu chạy ML local)
- Node.js 18+ (nếu dev frontend local)
- Arduino IDE 2.x + board Seeed XIAO ESP32C3 (nếu flash firmware)
- Chrome hoặc Edge (Web Bluetooth API)

---

## Cài đặt & Chạy

### 1. Clone repo và tạo file `.env`

```bash
git clone <repo-url>
cd Smart\ Insole

cp .env.example .env
# Mở .env và chỉnh các giá trị nếu cần (token, password, model path...)
```

### 2. Huấn luyện mô hình (pipeline v2)

> Bỏ qua nếu đã có `ml/models/v2/` (gait_nn.keras, gait_features.joblib, config.json).

```bash
pip install -r ml/requirements.txt
# Tải GaitPDB (PhysioNet) và giải nén các file *.txt vào ml/data/raw/gaitpdb/
#   https://physionet.org/content/gaitpdb/1.0.0/

# Chạy từ thư mục gốc project:
python ml/src/tune.py features --trials 300          # dò mô hình đặc trưng (~15 phút)
python ml/src/tune.py nn --trials 50 --skip-bilstm   # dò mạng nơ-ron (vài giờ trên CPU)
python ml/src/tune.py final --nn-seeds 3            # ghép (CNN × 3 seed + đặc trưng), chọn ngưỡng, đánh giá TEST, lưu ml/models/v2/
```

Quy trình đánh giá: chia **theo người** — 20% số người giữ riêng làm TEST (không dùng khi dò),
80% còn lại dò tham số bằng 5-fold theo người. Kết quả: `ml/experiments/tuning/final_report.json`.

`MODEL_PATH` trong `.env` trỏ tới thư mục `ml/models/v2`.

### 3. Build frontend

```bash
cd frontend
npm install
npm run build                    # tạo frontend/dist/
```

### 4. Khởi động toàn bộ hệ thống

```bash
# Từ thư mục gốc Smart Insole/
docker-compose up --build
```

| Service | URL |
|---|---|
| Giao diện bác sĩ | http://localhost |
| FastAPI Swagger | http://localhost:8100/docs |
| InfluxDB UI | http://localhost:8086 |
| Health check | http://localhost:8100/health |

Dừng và xóa data:
```bash
docker-compose down -v
```

---

## Cấu trúc thư mục

```
Smart Insole/
├── .env.example              # Mẫu biến môi trường — copy thành .env
├── .gitignore
├── docker-compose.yml
├── nginx/
│   └── nginx.conf
│
├── firmware/
│   └── smart_insole/
│       └── smart_insole.ino  # Flash lên Seeed XIAO ESP32C3
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── main.py           # FastAPI entry point
│       ├── config.py         # Đọc biến từ .env
│       ├── models/schemas.py # Pydantic schemas
│       ├── routers/          # patients, sessions, predictions, websocket, auth, families
│       └── services/
│           ├── db_service.py # PostgreSQL + InfluxDB
│           ├── family_service.py # tài khoản, nhóm gia đình, quyền truy cập
│           └── ml_service.py # Load model, chạy inference
│
├── frontend/
│   ├── vite.config.js
│   ├── src/
│   │   ├── App.jsx
│   │   ├── pages/            # Dashboard, Examination, Report
│   │   ├── mobile/           # app điện thoại (Capacitor, Android / iOS)
│   │   ├── components/       # BLEConnect, SensorChart, ResultDisplay, ...
│   │   ├── hooks/useBLE.js   # Web Bluetooth logic
│   │   └── services/         # apiService.js, bleServices.js
│   └── dist/                 # Build output (gitignored)
│
└── ml/
    ├── requirements.txt
    ├── data/
    │   ├── raw/              # Dataset gốc GaitPDB (gitignored)
    │   └── processed/        # .npy đã preprocess (gitignored)
    ├── models/v2/            # mô hình đang dùng (NN + đặc trưng + config.json)
    ├── experiments/          # sensor_ablation.py, tuning/ (Optuna, final_report.json)
    ├── notebooks/            # notebook khám phá dữ liệu (v1)
    └── src/
        ├── gait_data.py      # đọc GaitPDB, ánh xạ 4 cảm biến, tiền xử lý, đặc trưng nhịp bước, chia theo người
        ├── gait_models.py    # CNN 1D (+ tăng cường dữ liệu), mô hình đặc trưng
        ├── tune.py           # dò siêu tham số + đánh giá cuối
        ├── inference.py      # suy luận mức phiên (backend dùng)
        └── preprocess.py, model.py, train.py, evaluate.py   # pipeline v1 cũ (chỉ để tham khảo)
```

---

## Workflow phòng khám

1. Bác sĩ mở trình duyệt → http://localhost
2. **Tạo bệnh nhân** mới hoặc tìm bệnh nhân cũ
3. **Bắt đầu phiên khám** → hệ thống tạo session ID
4. **Kết nối BLE** → chọn thiết bị `SmartInsole` qua Web Bluetooth
5. Bệnh nhân đi bộ bình thường ≥ 1–2 phút → dữ liệu FSR (mV) stream 50 Hz qua WebSocket
6. Mỗi 5 giây hiển thị ước lượng tạm thời (tính trên toàn bộ tín hiệu đã nhận)
7. **Dừng đo** → chẩn đoán trên cả phiên → xem báo cáo

---

## App điện thoại và nhóm gia đình

Người nhà đo hộ và người thân ở xa có tài khoản, cùng một nhóm; người được đo chỉ là hồ sơ, không cần tài khoản.

1. Mở app → nhập địa chỉ máy chủ → **Tạo tài khoản** (số điện thoại + mật khẩu)
2. Người đầu tiên **Tạo nhóm mới**; vào mục **Nhóm** để lấy mã mời 6 số
3. Người thân tạo tài khoản, nhập mã mời → thấy hồ sơ và lịch sử đo, sửa được thông tin và ghi chú
4. Chủ nhóm đổi được mã mời, xoá thành viên, xoá hồ sơ

Hồ sơ của nhóm không hiện trên web bác sĩ, và chỉ thành viên nhóm gọi API được. Hai điện thoại phải dùng
chung một máy chủ: khác thành phố thì máy chủ phải đặt trên Internet, có HTTPS, và cần thêm đăng nhập cho web
bác sĩ trước đó (các API phòng khám hiện chưa yêu cầu đăng nhập).

Thử trên trình duyệt, không cần lót giày: http://localhost:5180/?mobile&mock

Kiểm thử backend (không cần Docker):

```bash
python backend/tests/e2e_session.py   # phiên đo + mô hình
python backend/tests/e2e_family.py    # tài khoản, nhóm, quyền truy cập
```

---

## Hardware — Sơ đồ chân ESP32C3

| Cảm biến | Vị trí | Chân | ADC |
|---|---|---|---|
| S1 | Ụ ngón cái | GPIO4 (D2) | ESP32 (analogReadMilliVolts) |
| S2 | Ngón cái | ADS1115 A0 | 16-bit (0.125 mV/LSB) |
| S3 | Ụ ngón út | GPIO2 (D0) | ESP32 (analogReadMilliVolts) |
| S4 | Gót chân | GPIO3 (D1) | ESP32 (analogReadMilliVolts) |

Mỗi FSR: 3.3V — FSR — điểm đo — 10 kΩ — GND (không bật INPUT_PULLUP).
ADS1115: SDA→D4 (GPIO6), SCL→D5 (GPIO7), VDD→3.3V, ADDR→GND (0x48).
Gói BLE 8 byte: 4 × uint16 big-endian, đơn vị mV (0–3300), áp lực tăng → điện áp tăng.

### Thư viện Arduino cần cài
- **NimBLE-Arduino** (by h2zero)
- **Adafruit ADS1X15** (by Adafruit)

---

## API nhanh

```
GET  /health                          # Trạng thái hệ thống
POST /api/v1/patients                 # Tạo bệnh nhân
POST /api/v1/sessions                 # Bắt đầu phiên khám
WS   /api/v1/ws/session/{id}         # Stream sensor data
PATCH /api/v1/sessions/{id}/end      # Kết thúc phiên (idempotent; WS session_end cũng kết thúc)
GET  /api/v1/sessions/{id}/diagnosis # Xem báo cáo
POST /api/v1/auth/register | login   # Tài khoản app, trả token (Authorization: Bearer ...)
POST /api/v1/families | families/join # Tạo nhóm / vào nhóm bằng mã mời
GET  /api/v1/families/me/patients    # Hồ sơ của nhóm
```

Xem đầy đủ tại: http://localhost:8100/docs

---

## Biến môi trường quan trọng

| Biến | Mô tả |
|---|---|
| `POSTGRES_URL` | Connection string PostgreSQL |
| `INFLUXDB_URL` | URL InfluxDB service |
| `INFLUXDB_TOKEN` | API token InfluxDB |
| `MODEL_PATH` | Thư mục mô hình v2 (mặc định `ml/models/v2`) |
| `LIVE_UPDATE_SEC` | Chu kỳ gửi ước lượng tạm thời (mặc định 5 s) |

Xem toàn bộ trong `.env.example`.

---

## Dev local (không Docker)

```bash
# Backend (chạy từ thư mục gốc để MODEL_PATH tương đối đúng)
python -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt
PYTHONPATH=backend uvicorn app.main:app --reload --port 8100

# Frontend (terminal khác)
cd frontend
npm install
npm run dev                      # http://localhost:5180
```

Lưu ý: cần PostgreSQL và InfluxDB đang chạy (có thể dùng Docker chỉ cho 2 service đó):
```bash
docker-compose up postgres influxdb
```