"""
websocket.py — Truyền dữ liệu thời gian thực
=============================================
WS /api/v1/ws/session/{session_id}

Luồng:
  1. Frontend mở WebSocket khi bắt đầu đo, gửi từng mẫu BLE (50 Hz, mV).
  2. Backend lưu mẫu vào bộ đệm của phiên + ghi InfluxDB theo lô 2 s.
  3. Mỗi LIVE_UPDATE_SEC giây (khi đã đủ dữ liệu tối thiểu) chạy mô hình trên TOÀN BỘ
     tín hiệu đã nhận → gửi window_result (ước lượng tạm thời).
  4. Frontend gửi session_end → backend chẩn đoán cả phiên (finalize_session, idempotent)
     → gửi diagnosis → đóng.
  Nếu WebSocket rớt giữa chừng, bộ đệm vẫn được giữ; PATCH /sessions/{id}/end sẽ
  chẩn đoán từ bộ đệm đó (hoặc từ InfluxDB nếu backend đã khởi động lại).

Phiên của hồ sơ thuộc nhóm gia đình: message ĐẦU TIÊN phải là "auth" với token của thành viên nhóm
(trình duyệt không gửi được header Authorization qua WebSocket; không để token trong URL vì URL bị ghi log).

Message:
  Vào : {"type": "auth",          "payload": {"token": "..."}}
        {"type": "sensor_sample", "payload": {s1, s2, s3, s4, ts}}
        {"type": "session_end",   "payload": {"walk_speed_mps": 1.05}}   # tốc độ đi 10 m: không bắt buộc
  Ra  : {"type": "window_result", "payload": WindowPrediction}
        {"type": "diagnosis",     "payload": SessionDiagnosis}
        {"type": "error",         "payload": {"message": "..."}}
"""

import asyncio
import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import settings
from app.models.schemas import SensorReading, SessionEnd, WSMessageType
from app.services.db_service import get_db, get_influx, get_session_by_id, save_prediction
from app.services.family_service import can_access, membership, user_from_token
from app.services.ml_service import ml_service
from app.services.session_service import finalize_session

log = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])

INFLUX_BATCH = 100      # 2 s @ 50 Hz


class ConnectionManager:
    """Mỗi phiên chỉ có 1 WebSocket."""

    def __init__(self):
        self._active: dict[int, WebSocket] = {}

    async def connect(self, session_id: int, ws: WebSocket, accepted: bool = False) -> bool:
        if session_id in self._active:
            await ws.close(code=1008, reason=f"Session {session_id} đang có kết nối khác")
            return False
        if len(self._active) >= settings.WS_MAX_CONNECTIONS:
            await ws.close(code=1013, reason="Quá nhiều kết nối")
            return False
        if not accepted:
            await ws.accept()
        self._active[session_id] = ws
        return True

    def disconnect(self, session_id: int) -> None:
        self._active.pop(session_id, None)


manager = ConnectionManager()


async def _send(ws: WebSocket, msg_type: str, payload: dict) -> None:
    await ws.send_text(json.dumps({"type": msg_type, "payload": payload}))


async def _send_error(ws: WebSocket, message: str) -> None:
    await _send(ws, WSMessageType.ERROR, {"message": message})


async def _authorized(ws: WebSocket, db: Session, patient) -> bool:
    """Chờ message auth (tối đa 10 s) và kiểm tra token thuộc thành viên của nhóm có hồ sơ này."""
    try:
        msg = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10.0))
        if msg["type"] != WSMessageType.AUTH:
            return False
        user = user_from_token(db, str(msg["payload"]["token"]))
    except (asyncio.TimeoutError, WebSocketDisconnect, json.JSONDecodeError, KeyError, TypeError):
        return False
    m = membership(db, user) if user else None
    return m is not None and can_access(patient, m.family_id)


class InfluxBatcher:
    """Gom mẫu và ghi InfluxDB theo lô; flush() ghi nốt phần lẻ khi kết thúc."""

    def __init__(self, session_id: int):
        self.session_id = session_id
        self.batch_id = 0
        self.vals: list[tuple] = []
        self.last_ts = None
        try:
            self.influx = get_influx()
        except RuntimeError as e:
            log.warning("InfluxDB không sẵn sàng: %s", e)
            self.influx = None

    def add(self, r: SensorReading, ts: datetime) -> None:
        self.vals.append((r.s1, r.s2, r.s3, r.s4)); self.last_ts = ts
        if len(self.vals) >= INFLUX_BATCH:
            self.flush()

    def flush(self) -> None:
        if not self.vals or self.influx is None:
            self.vals = []
            return
        s1, s2, s3, s4 = (list(c) for c in zip(*self.vals))
        try:
            self.influx.write_sensor_window(session_id=self.session_id, window_id=self.batch_id,
                                            timestamp=self.last_ts, s1_values=s1, s2_values=s2,
                                            s3_values=s3, s4_values=s4)
        except Exception as e:  # noqa: BLE001
            log.warning("InfluxDB write error: %s", e)
        self.batch_id += 1
        self.vals = []


@router.websocket("/ws/session/{session_id}")
async def websocket_session(session_id: int, ws: WebSocket, db: Session = Depends(get_db)):
    session = get_session_by_id(db, session_id)
    if not session or session.status != "active":
        await ws.accept()
        await _send_error(ws, f"Session {session_id} không hợp lệ hoặc đã kết thúc")
        await ws.close()
        return
    needs_auth = session.patient.family_id is not None
    if needs_auth:
        await ws.accept()
        if not await _authorized(ws, db, session.patient):
            await _send_error(ws, "Không có quyền với phiên đo này")
            await ws.close(code=1008)
            return
    if not await manager.connect(session_id, ws, accepted=needs_auth):
        return

    buf = ml_service.get_buffer(session_id)
    influx = InfluxBatcher(session_id)
    live_task: asyncio.Task | None = None

    async def run_live_update():
        try:
            pred = await ml_service.live_update(buf)
            if pred is None:
                return
            try:
                save_prediction(db, session_id, pred)
            except Exception as e:  # noqa: BLE001
                log.warning("DB save prediction error: %s", e)
            await _send(ws, WSMessageType.WINDOW_RESULT, pred.model_dump())
        except Exception as e:  # noqa: BLE001
            log.warning("Live update lỗi (session %d): %s", session_id, e)

    try:
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await _send_error(ws, "Timeout — không nhận được dữ liệu trong 30 giây")
                break
            try:
                msg = json.loads(raw)
                msg_type, payload = msg.get("type", ""), msg.get("payload", {})
            except (json.JSONDecodeError, AttributeError):
                await _send_error(ws, "Định dạng message không hợp lệ — cần JSON")
                continue

            if msg_type == WSMessageType.SENSOR_SAMPLE:
                try:
                    r = SensorReading(**payload)
                except Exception as e:  # noqa: BLE001
                    await _send_error(ws, f"Sensor data không hợp lệ: {e}")
                    continue
                buf.add(r.s1, r.s2, r.s3, r.s4)
                influx.add(r, datetime.fromtimestamp(r.ts / 1000.0, tz=timezone.utc))
                # chỉ chạy 1 lần cập nhật tại một thời điểm, không chặn việc nhận mẫu
                if (live_task is None or live_task.done()) and ml_service.live_due(buf):
                    live_task = asyncio.create_task(run_live_update())

            elif msg_type == WSMessageType.AUTH:
                continue                            # phiên phòng khám: không cần đăng nhập

            elif msg_type == WSMessageType.SESSION_END:
                influx.flush()
                if live_task is not None:
                    await asyncio.gather(live_task, return_exceptions=True)
                try:
                    end = SessionEnd.model_validate(payload or {})
                except ValidationError as e:
                    await _send_error(ws, f"session_end không hợp lệ: {e.errors()[0]['msg']}")
                    continue
                try:
                    diagnosis = await finalize_session(db, session_id, notes=end.notes,
                                                       walk_speed_mps=end.walk_speed_mps)
                    await _send(ws, WSMessageType.DIAGNOSIS, diagnosis.model_dump())
                except Exception as e:  # noqa: BLE001
                    await _send_error(ws, f"Không chẩn đoán được: {e}")
                break

            else:
                await _send_error(ws, f"Loại message không hỗ trợ: '{msg_type}'")

    except WebSocketDisconnect:
        log.info("WS client disconnected: session=%d", session_id)
    except Exception as e:  # noqa: BLE001
        log.error("WS unexpected error session=%d: %s", session_id, e)
        try:
            await _send_error(ws, f"Lỗi server: {e}")
        except Exception:  # noqa: BLE001
            pass
    finally:
        influx.flush()
        if live_task is not None and not live_task.done():
            live_task.cancel()
        manager.disconnect(session_id)
        log.info("WS session=%d đóng — %d mẫu trong bộ đệm", session_id, buf.n)
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
