"""
e2e_session.py — Kiểm thử end-to-end backend (không cần PostgreSQL / InfluxDB / thiết bị)
========================================================================================
TestClient + SQLite tạm; phát lại bản ghi GaitPDB (người thuộc tập TEST) dưới dạng điện áp
lót giày (mV) qua WebSocket, kiểm tra: ước lượng tạm thời, chẩn đoán cuối phiên, PATCH /end
idempotent, GET /diagnosis, có/không tốc độ đi (decision_method), tốc độ ngoài khoảng, danh sách phiên có nhãn, phiên quá ngắn, năm sinh không hợp lệ.

Chạy từ thư mục gốc project (cần mô hình ở ml/models/v2):
    python backend/tests/e2e_session.py
"""
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
db = Path(tempfile.gettempdir()) / "smartinsole_e2e.db"
db.unlink(missing_ok=True)
os.environ["POSTGRES_URL"] = "sqlite:///" + str(db).replace("\\", "/")
os.environ["INFLUXDB_URL"] = "http://127.0.0.1:9"          # không có InfluxDB → ghi lỗi nhanh, bỏ qua
os.environ["MODEL_PATH"] = "ml/models/v2"
os.environ["DEBUG"] = "false"
sys.path.insert(0, str(ROOT / "backend")); sys.path.insert(0, str(ROOT / "ml" / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from gait_data import holdout_split, load_recordings, load_speeds  # noqa: E402

recs = load_recordings()
_, test = holdout_split(recs)
picks = [r for r in recs if r.subject in set(test) and r.walk == 1]
speeds = load_speeds()
# PD gửi tốc độ đi (bài 10 m) → bộ kết hợp; CO không gửi → quy tắc chỉ lót giày
cases = [("PD", next(r for r in picks if r.label == 1 and speeds.get(r.subject)), True),
         ("CO", next(r for r in picks if r.label == 0), False)]


def to_mv(r, seconds=90):
    """Lực (N) @100 Hz → điện áp cầu phân áp FSR (mV) @50 Hz."""
    f = r.right[::2][: seconds * 50].astype(float)
    return 3300 * f / (f + np.percentile(f, 99, axis=0) + 1e-6)


fails = []
with TestClient(app) as c:
    h = c.get("/health"); print("health", h.status_code, h.json()["services"]["ml_model"])
    pat = c.post("/api/v1/patients", json={"full_name": "Test BN", "birth_year": 1950, "gender": "male"}).json()
    bad = c.post("/api/v1/patients", json={"full_name": "Tuong lai", "birth_year": 2100, "gender": "male"})
    print("birth_year 2100 →", bad.status_code); fails += [] if bad.status_code == 422 else ["birth_year"]
    for name, r, with_speed in cases:
        sess = c.post("/api/v1/sessions", json={"patient_id": pat["id"]}).json()
        x = to_mv(r); t0 = time.time(); live = []
        with c.websocket_connect(f"/api/v1/ws/session/{sess['id']}") as ws:
            for i, v in enumerate(x):
                ws.send_json({"type": "sensor_sample", "payload": {"s1": float(v[0]), "s2": float(v[1]),
                              "s3": float(v[2]), "s4": float(v[3]), "ts": 1.7e12 + i * 20}})
            end = {"walk_speed_mps": float(speeds[r.subject])} if with_speed else {}
            ws.send_json({"type": "session_end", "payload": end})
            while True:
                m = ws.receive_json()
                if m["type"] == "window_result":
                    live.append(round(m["payload"]["probabilities"]["Parkinson"], 3))
                elif m["type"] == "diagnosis":
                    diag = m["payload"]; break
                else:
                    print("WS", m); fails.append("ws"); break
        print(f"\n[{name}] {r.file} label={r.label} live={live}")
        print("  diagnosis:", {k: diag.get(k) for k in ("diagnosis", "prob_parkinson", "prob_nn", "prob_features",
                                                         "threshold", "uncertain_delta", "duration_sec", "n_strides",
                                                         "sufficient_data", "prob_insole", "walk_speed_mps",
                                                         "decision_method")})
        want = "insole+speed" if with_speed else "insole"
        if diag.get("decision_method") != want:
            fails.append(f"method {name}")
        again = c.patch(f"/api/v1/sessions/{sess['id']}/end", json={})
        ok = again.status_code == 200 and again.json()["diagnosis"] == diag["diagnosis"]
        print("  PATCH /end lần 2:", again.status_code, ok); fails += [] if ok else ["idempotent"]
        g = c.get(f"/api/v1/sessions/{sess['id']}/diagnosis").json()
        print("  GET /diagnosis prob:", g["prob_parkinson"], "delta:", g.get("uncertain_delta"))
        print(f"  ({time.time() - t0:.1f}s)")
        fails += [] if live else ["live"]
    lst = c.get(f"/api/v1/patients/{pat['id']}/sessions").json()
    print("\nsessions:", [(s["id"], s["status"], s["diagnosis"]) for s in lst])
    s4 = c.post("/api/v1/sessions", json={"patient_id": pat["id"]}).json()
    fast = c.patch(f"/api/v1/sessions/{s4['id']}/end", json={"walk_speed_mps": 5.0})
    print("walk_speed 5.0 →", fast.status_code); fails += [] if fast.status_code == 422 else ["speed range"]
    s3 = c.post("/api/v1/sessions", json={"patient_id": pat["id"]}).json()
    short = c.patch(f"/api/v1/sessions/{s3['id']}/end", json={}).json()["diagnosis"]
    print("short session PATCH:", short); fails += [] if short == "Insufficient data" else ["short"]
    print("model info:", c.get("/api/v1/model/info").json())
print("\nKẾT QUẢ:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
