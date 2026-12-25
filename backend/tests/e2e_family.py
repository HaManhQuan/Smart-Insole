"""
e2e_family.py — Kiểm thử tài khoản và nhóm gia đình (không cần PostgreSQL / InfluxDB / thiết bị)
================================================================================================
TestClient + SQLite tạm. DB được tạo sẵn bảng patients kiểu CŨ (chưa có family_id) để kiểm tra
migration. Kịch bản: cô ở TP.HCM tạo nhóm và đo, cháu ở Hà Nội vào nhóm bằng mã mời để xem và sửa,
người ngoài không truy cập được bằng REST lẫn WebSocket.

Chạy từ thư mục gốc project:
    python backend/tests/e2e_family.py
"""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
db = Path(tempfile.gettempdir()) / "smartinsole_family.db"
db.unlink(missing_ok=True)
con = sqlite3.connect(db)
con.executescript("""
CREATE TABLE patients (id INTEGER PRIMARY KEY, full_name VARCHAR(120) NOT NULL, birth_year INTEGER NOT NULL,
  gender VARCHAR(10) NOT NULL, phone VARCHAR(20), notes TEXT, created_at DATETIME);
INSERT INTO patients VALUES (1, 'Ông Hà', 1948, 'male', NULL, NULL, '2026-12-01 00:00:00');
INSERT INTO patients VALUES (2, 'Bệnh nhân phòng khám', 1950, 'female', NULL, NULL, '2026-12-01 00:00:00');
""")
con.commit(); con.close()
os.environ["POSTGRES_URL"] = "sqlite:///" + str(db).replace("\\", "/")
os.environ["INFLUXDB_URL"] = "http://127.0.0.1:9"
os.environ["MODEL_PATH"] = "ml/models/v2"
os.environ["DEBUG"] = "false"
sys.path.insert(0, str(ROOT / "backend")); sys.path.insert(0, str(ROOT / "ml" / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

fails = []
V = "/api/v1"


def check(name, got, want):
    ok = got == want
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f": nhận {got!r}, cần {want!r}"))
    if not ok:
        fails.append(name)


with TestClient(app) as c:
    def call(method, path, token=None, **kw):
        return c.request(method, V + path, headers={"Authorization": f"Bearer {token}"} if token else {}, **kw)

    def signup(phone, name):
        r = call("POST", "/auth/register", json={"phone": phone, "display_name": name, "password": "matkhau1"})
        check(f"đăng ký {name}", r.status_code, 201)
        return r.json()["token"]

    print("Tài khoản")
    co, quan, la = signup("0912 345 678", "Cô Lan"), signup("0987654321", "Quân"), signup("0900000001", "Người lạ")
    r = call("POST", "/auth/register", json={"phone": "0912345678", "display_name": "X", "password": "matkhau1"})
    check("số điện thoại trùng (khác cách viết) → 409", r.status_code, 409)
    check("mật khẩu ngắn → 422", call("POST", "/auth/register", json={"phone": "0911111111", "display_name": "X",
                                                                       "password": "123"}).status_code, 422)
    check("đăng nhập đúng", call("POST", "/auth/login", json={"phone": "0912345678", "password": "matkhau1"}).status_code, 200)
    codes = [call("POST", "/auth/login", json={"phone": "0900000001", "password": "sai"}).status_code for _ in range(11)]
    check("sai mật khẩu 10 lần → 401, lần 11 → 429", codes, [401] * 10 + [429])
    check("không token → 401", call("GET", "/auth/me").status_code, 401)
    check("token sai → 401", call("GET", "/auth/me", "abc").status_code, 401)
    check("chưa có nhóm", call("GET", "/auth/me", co).json()["family"], None)

    print("Nhóm")
    check("chưa có nhóm → 404", call("GET", "/families/me/patients", co).status_code, 404)
    fam = call("POST", "/families", co, json={"name": "Gia đình Hà"}).json()
    code = fam["invite_code"]
    check("mã mời 6 số", len(code) == 6 and code.isdigit(), True)
    check("tạo nhóm thứ hai → 409", call("POST", "/families", co, json={"name": "B"}).status_code, 409)
    wrong = f"{(int(code) + 1) % 10 ** 6:06d}"
    check("mã sai → 404", call("POST", "/families/join", quan, json={"code": wrong}).status_code, 404)
    j = call("POST", "/families/join", quan, json={"code": f"{code[:3]} {code[3:]}"})
    check("vào nhóm bằng mã", (j.status_code, j.json()["my_role"], len(j.json()["members"])), (200, "member", 2))
    check("nhập lại mã nhóm mình → 200", call("POST", "/families/join", quan, json={"code": code}).status_code, 200)
    check("thành viên tạo mã mới → 403", call("POST", "/families/me/invite-code", quan).status_code, 403)

    print("Hồ sơ")
    p = call("POST", "/families/me/patients", co, json={"full_name": "Bà Hà", "birth_year": 1950, "gender": "female"})
    check("thêm hồ sơ", p.status_code, 201)
    ba = p.json()["id"]
    items = [{"id": 1, "full_name": "Ông Hà", "birth_year": 1948}, {"id": 2, "full_name": "đoán bừa", "birth_year": 1950}]
    a = call("POST", "/families/me/patients/attach", co, json={"patients": items}).json()
    check("đưa hồ sơ cũ vào nhóm, bỏ hồ sơ không khớp tên", [x["id"] for x in a], [1])
    check("cháu thấy hồ sơ", [x["id"] for x in call("GET", "/families/me/patients", quan).json()], [1, ba])
    u = call("PATCH", f"/families/me/patients/{ba}", quan, json={"notes": "Uống thuốc huyết áp"})
    check("cháu sửa ghi chú", (u.status_code, u.json()["notes"], u.json()["full_name"]), (200, "Uống thuốc huyết áp", "Bà Hà"))
    check("web bác sĩ không liệt kê hồ sơ gia đình", [x["id"] for x in call("GET", "/patients").json()["items"]], [2])

    print("Đo và quyền truy cập")
    s = call("POST", "/sessions", co, json={"patient_id": ba})
    check("cô tạo phiên đo", s.status_code, 201)
    sid = s.json()["id"]
    for who, t in (("không đăng nhập", None), ("người ngoài nhóm", la)):
        got = [call(m, path, t, **kw).status_code for m, path, kw in (
            ("GET", f"/patients/{ba}", {}), ("GET", f"/patients/{ba}/sessions", {}),
            ("POST", "/sessions", {"json": {"patient_id": ba}}), ("GET", f"/sessions/{sid}", {}),
            ("PATCH", f"/sessions/{sid}/end", {"json": {}}), ("GET", f"/sessions/{sid}/predictions", {}),
            ("GET", f"/sessions/{sid}/diagnosis", {}))]
        check(f"{who} → 404 mọi API", got, [404] * 7)
    for who, first in (("không gửi auth", {"type": "session_end", "payload": {}}),
                       ("token người ngoài", {"type": "auth", "payload": {"token": la}})):
        with c.websocket_connect(f"{V}/ws/session/{sid}") as ws:
            ws.send_json(first)
            check(f"WebSocket {who} → bị từ chối", ws.receive_json()["type"], "error")
    with c.websocket_connect(f"{V}/ws/session/{sid}") as ws:
        ws.send_json({"type": "auth", "payload": {"token": co}})
        for i in range(100):
            ws.send_json({"type": "sensor_sample", "payload": {"s1": 100, "s2": 100, "s3": 100, "s4": 100, "ts": 1.7e12 + i * 20}})
        ws.send_json({"type": "session_end", "payload": {}})
        check("WebSocket của cô nhận kết quả", ws.receive_json()["type"], "diagnosis")
    h = call("GET", f"/families/me/patients/{ba}/sessions", quan).json()
    check("cháu xem được lần đo", [(x["id"], x["diagnosis"]) for x in h], [(sid, "Insufficient data")])
    clinic = call("POST", "/sessions", json={"patient_id": 2}).json()["id"]
    with c.websocket_connect(f"{V}/ws/session/{clinic}") as ws:
        ws.send_json({"type": "session_end", "payload": {}})
        check("phiên phòng khám không cần đăng nhập", ws.receive_json()["type"], "diagnosis")

    print("Rời nhóm, xoá")
    uid = {m["display_name"]: m["user_id"] for m in call("GET", "/families/me", co).json()["members"]}
    check("cháu xoá cô → 403", call("DELETE", f"/families/me/members/{uid['Cô Lan']}", quan).status_code, 403)
    check("chủ nhóm rời khi còn người → 409", call("DELETE", f"/families/me/members/{uid['Cô Lan']}", co).status_code, 409)
    check("cháu xoá hồ sơ → 403", call("DELETE", f"/families/me/patients/{ba}", quan).status_code, 403)
    check("chủ nhóm xoá cháu", call("DELETE", f"/families/me/members/{uid['Quân']}", co).status_code, 204)
    check("người bị xoá mất quyền xem", call("GET", f"/patients/{ba}", quan).status_code, 404)
    check("mã cũ hết hiệu lực", call("POST", "/families/join", quan, json={"code": code}).status_code, 404)
    check("còn hồ sơ → chưa rời được", call("DELETE", f"/families/me/members/{uid['Cô Lan']}", co).status_code, 409)
    check("xoá hồ sơ", [call("DELETE", f"/families/me/patients/{i}", co).status_code for i in (ba, 1)], [204, 204])
    check("phiên đo bị xoá theo", call("GET", f"/sessions/{sid}", co).status_code, 404)
    check("nhóm trống → rời được", call("DELETE", f"/families/me/members/{uid['Cô Lan']}", co).status_code, 204)
    check("đăng xuất", call("POST", "/auth/logout", co).status_code, 204)
    check("token đã huỷ → 401", call("GET", "/auth/me", co).status_code, 401)

print("\nKẾT QUẢ:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
