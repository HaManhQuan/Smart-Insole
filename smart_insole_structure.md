# Smart Insole — Cấu trúc dự án hoàn chỉnh

```
smart-insole/
│
├── firmware/
│   ├── smart_insole/
│   │   └── smart_insole.ino          ← Firmware chính: FSR + ADS1115 + BLE, packet 8 byte, 50Hz
│   └── tests/
│       ├── test_fsr/
│       │   └── test_fsr.ino          ← Test đọc 3 ADC nội + 1 ADS1115, in Serial 115200
│       └── test_ble/
│           └── test_ble.ino          ← Test BLE advertisement + notify, dùng nRF Connect kiểm tra
│
├── ml/
│   ├── data/
│   │   ├── raw/                      ← Dataset gốc PhysioNet (KHÔNG commit — thêm vào .gitignore)
│   │   │   ├── gaitpdb/              ← Gait in Parkinson's Disease (physionet.org/content/gaitpdb)
│   │   │   └── gaitndd/              ← Gait in Neurodegenerative Disease (physionet.org/content/gaitndd)
│   │   └── processed/                ← Numpy arrays sau preprocessing (KHÔNG commit)
│   │       ├── X_train.npy
│   │       ├── X_val.npy
│   │       ├── X_test.npy
│   │       ├── y_train.npy
│   │       ├── y_val.npy
│   │       └── y_test.npy
│   ├── notebooks/
│   │   ├── 01_explore_data.ipynb     ← Khám phá GaitPDB: waveform, phân bố class, missing data
│   │   ├── 02_preprocess.ipynb       ← Test pipeline: 16→4 sensor, normalize, downsample, window
│   │   └── 03_train_model.ipynb      ← Train LSTM, vẽ learning curve, confusion matrix
│   ├── src/
│   │   ├── preprocess.py             ← Pipeline: aggregate 16→4, normalize, 100Hz→50Hz, sliding window
│   │   ├── model.py                  ← LSTM architecture: Input(100,4)→LSTM(64)→LSTM(32)→Dense(3)
│   │   ├── train.py                  ← Train loop: EarlyStopping, ModelCheckpoint, class weights
│   │   ├── evaluate.py               ← Metrics: confusion matrix, ROC-AUC, export JSON
│   │   └── inference.py              ← [BỔ SUNG] Load model + hàm predict(window) → {label, confidence}
│   │                                    Được import bởi backend/ml_service.py — tách khỏi train.py
│   ├── models/
│   │   ├── lstm_v1.h5                ← Model đã train (KHÔNG commit)
│   │   └── label_encoder.pkl         ← LabelEncoder để decode class index → tên
│   └── requirements.txt              ← tensorflow, numpy, scipy, scikit-learn, pandas, matplotlib
│
├── backend/
│   ├── app/
│   │   ├── main.py                   ← FastAPI app, mount routers, CORS, startup load model
│   │   ├── config.py                 ← [BỔ SUNG] Tập trung cấu hình từ .env (pydantic-settings)
│   │   │                                POSTGRES_URL, INFLUXDB_URL, INFLUXDB_TOKEN, MODEL_PATH, CORS_ORIGINS
│   │   ├── routers/
│   │   │   ├── patients.py           ← CRUD bệnh nhân: GET/POST /patients, GET /patients/{id}
│   │   │   ├── sessions.py           ← Tạo/đóng phiên khám, ghi batch sensor vào InfluxDB
│   │   │   ├── predictions.py        ← POST /predict: nhận window → gọi ml_service → trả kết quả
│   │   │   └── websocket.py          ← [BỔ SUNG] WS /ws/session/{id}: stream sensor real-time
│   │   │                                Frontend gửi data 50Hz qua WebSocket thay vì REST polling
│   │   ├── models/
│   │   │   └── schemas.py            ← Pydantic: Patient, Session, SensorReading, PredictionResult
│   │   └── services/
│   │       ├── ml_service.py         ← Load inference.py, expose predict(), singleton pattern
│   │       └── db_service.py         ← SQLAlchemy (PostgreSQL) + InfluxDB client, CRUD functions
│   ├── requirements.txt              ← fastapi, uvicorn, sqlalchemy, psycopg2, influxdb-client,
│   │                                    tensorflow, pydantic-settings, websockets
│   └── Dockerfile
│
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── components/
│   │   │   ├── BLEConnect.jsx        ← Nút kết nối, trạng thái connected/disconnected
│   │   │   ├── SensorChart.jsx       ← Chart.js real-time, 4 sensor, throttle 50Hz→10Hz cho UI
│   │   │   ├── PatientForm.jsx       ← Form nhập thông tin bệnh nhân, POST /patients
│   │   │   └── ResultDisplay.jsx     ← Kết quả LSTM: label + confidence bar + timestamp
│   │   ├── hooks/
│   │   │   └── useBLE.js             ← [BỔ SUNG] Custom hook: {isConnected, sensorData, connect, disconnect}
│   │   │                                Bọc bleService.js, tái sử dụng ở mọi page cần BLE
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx         ← Danh sách bệnh nhân, lịch sử phiên, thống kê tổng quan
│   │   │   ├── Examination.jsx       ← Trang đo: BLEConnect + SensorChart + Start/Stop + ResultDisplay
│   │   │   └── Report.jsx            ← Báo cáo đầy đủ, nút in PDF
│   │   ├── services/
│   │   │   ├── bleService.js         ← Web Bluetooth API: scan→connect→notify→parse 8-byte packet
│   │   │   └── apiService.js         ← Axios wrapper gọi FastAPI REST + WebSocket helper
│   │   └── App.jsx                   ← React Router: / → Dashboard, /exam → Examination, /report → Report
│   └── package.json                  ← react, react-router-dom, chart.js, react-chartjs-2, axios
│
├── docker-compose.yml                ← Services: backend + postgres + influxdb + nginx
├── .env.example                      ← [BỔ SUNG] Template biến môi trường — commit file này
│                                        POSTGRES_URL=postgresql://user:pass@postgres:5432/smartinsole
│                                        INFLUXDB_URL=http://influxdb:8086
│                                        INFLUXDB_TOKEN=your-token-here
│                                        INFLUXDB_ORG=smartinsole
│                                        INFLUXDB_BUCKET=sensor_data
│                                        MODEL_PATH=./ml/models/lstm_v1.h5
│                                        CORS_ORIGINS=http://localhost:3000
├── .gitignore
└── README.md
```

---

## 5 file bổ sung — lý do cụ thể

| File | Vị trí | Tại sao cần |
|------|--------|-------------|
| `inference.py` | `ml/src/` | Tách logic load model + predict khỏi train.py. Backend import file này — không import train.py vì train.py có dependency nặng (matplotlib, sklearn) không cần thiết khi serving |
| `config.py` | `backend/app/` | Tập trung toàn bộ config từ .env vào một chỗ. Tránh hardcode URL/token rải rác trong code |
| `websocket.py` | `backend/app/routers/` | REST POST cho 50Hz data rất kém hiệu quả (100 request/giây). WebSocket duy trì 1 kết nối liên tục, phù hợp streaming real-time |
| `useBLE.js` | `frontend/src/hooks/` | Custom hook tái sử dụng BLE logic ở nhiều page mà không duplicate state management |
| `.env.example` | root | Commit template này để ai clone repo biết cần set variable gì. File .env thật không commit (secrets) |

---

## Thứ tự làm (tóm tắt)

```
Phase 1 — Firmware:    test_fsr.ino → test_ble.ino → smart_insole.ino
Phase 2 — ML:          01_explore → preprocess.py → 02_preprocess → model.py → train.py → evaluate.py → inference.py → 03_train
Phase 3 — Backend:     config.py → schemas.py → db_service.py → ml_service.py → patients.py → sessions.py → predictions.py → websocket.py → main.py → Dockerfile
Phase 4 — Frontend:    apiService.js → bleService.js → useBLE.js → BLEConnect.jsx → SensorChart.jsx → PatientForm.jsx → ResultDisplay.jsx → Examination.jsx → Dashboard.jsx → Report.jsx
Phase 5 — Deploy:      .env.example → docker-compose.yml → README.md
```

---

## Domain adaptation — train GaitPDB, dùng data thực tế

**Preprocessing mapping (GaitPDB 16 sensor → 4 sensor của bạn):**

```python
# GaitPDB columns (1-indexed): col1=time, col2-9=left foot, col10-17=right foot
# Chỉ dùng left foot (col 2-9) để match với 1 lót giày của bạn

def aggregate_gaitpdb_to_4sensors(row):
    left = row[1:9]   # 8 sensors left foot (Newton)
    S1 = (left[2] + left[3]) / 2   # metatarsal 1,2 → ụ ngón cái
    S2 = (left[6] + left[7]) / 2   # toe 1,2 → ngón cái
    S3 = left[5]                    # metatarsal 5 → ụ ngón út
    S4 = (left[0] + left[1]) / 2   # heel 1,2 → gót chân
    return [S1, S2, S3, S4]

# Sau đó normalize về [0, 1] per-subject
# Downsample 100Hz → 50Hz (lấy mỗi 2 sample)
# Sliding window: 100 timesteps, stride 50
# Output shape: (N, 100, 4) — khớp với phần cứng thực tế
```

**Kết quả:** Model train trên GaitPDB có thể predict trực tiếp trên data từ FSR402 của bạn sau khi áp dụng cùng preprocessing pipeline. Fine-tune với ~20–30 bệnh nhân thực tế sau sẽ tăng accuracy lên production level.
