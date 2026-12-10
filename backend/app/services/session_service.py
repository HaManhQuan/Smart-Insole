"""
session_service.py — Kết thúc phiên khám (một đường duy nhất, idempotent)
==========================================================================
Được gọi từ cả WebSocket (session_end) và REST (PATCH /sessions/{id}/end).
Khóa theo phiên → không bao giờ tạo 2 báo cáo cho 1 phiên.

Nguồn tín hiệu: bộ đệm RAM của phiên; nếu backend đã khởi động lại (mất RAM) thì đọc
lại từ InfluxDB.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sqlalchemy.orm import Session

from app.models.schemas import SessionDiagnosis
from app.services.db_service import end_session, get_influx, get_session_by_id, save_report
from app.services.ml_service import insufficient_diagnosis, ml_service

log = logging.getLogger(__name__)


class SessionNotFound(Exception):
    pass


def report_to_diagnosis(r) -> SessionDiagnosis:
    """ReportORM → SessionDiagnosis (dùng cho GET /diagnosis và gọi finalize lần 2)."""
    votes = r.vote_json or {}
    return SessionDiagnosis(
        diagnosis=r.diagnosis,
        label_index={"Normal": 0, "Parkinson": 1}.get(r.diagnosis, -1),
        confidence_mean=r.confidence_mean, vote_distribution=votes,
        total_windows=r.total_windows,
        confident_windows=round(r.total_windows * r.confident_ratio),
        confident_ratio=r.confident_ratio,
        sufficient_data=bool(r.sufficient_data) if r.sufficient_data is not None else r.diagnosis != "Insufficient data",
        prob_parkinson=r.prob_parkinson, prob_nn=r.prob_nn, prob_features=r.prob_features,
        threshold=r.threshold, uncertain_delta=r.uncertain_delta, duration_sec=r.duration_sec, n_strides=r.n_strides,
        gait=r.gait_json or {}, prob_insole=r.prob_insole, walk_speed_mps=r.walk_speed_mps,
        decision_method=r.decision_method,
    )


def _samples_from_influx(session_id: int) -> np.ndarray:
    try:
        rows = get_influx().query_session(session_id)
    except Exception as e:  # noqa: BLE001
        log.warning("Không đọc được InfluxDB cho session %d: %s", session_id, e)
        return np.empty((0, 4), np.float32)
    return np.array([[r["s1"], r["s2"], r["s3"], r["s4"]] for r in rows
                     if None not in (r["s1"], r["s2"], r["s3"], r["s4"])], np.float32).reshape(-1, 4)


async def finalize_session(db: Session, session_id: int, notes: Optional[str] = None,
                           walk_speed_mps: Optional[float] = None) -> SessionDiagnosis:
    async with ml_service.lock(session_id):
        s = get_session_by_id(db, session_id)
        if s is None:
            raise SessionNotFound(session_id)
        db.refresh(s)
        if s.report is not None:                       # đã kết thúc trước đó → trả lại kết quả cũ
            return report_to_diagnosis(s.report)

        buf = ml_service._buffers.get(session_id)
        x = buf.to_numpy() if buf is not None else np.empty((0, 4), np.float32)
        if len(x) == 0:
            x = _samples_from_influx(session_id)

        try:
            diagnosis = (await ml_service.diagnose(x, walk_speed_mps) if len(x)
                         else insufficient_diagnosis(0, "không có dữ liệu"))
        except Exception as e:  # noqa: BLE001  (mô hình chưa sẵn sàng...)
            log.error("Lỗi chẩn đoán session %d: %s", session_id, e)
            raise

        end_session(db, session_id, notes=notes)
        save_report(db, session_id, diagnosis, doctor_notes=notes)
        ml_service.drop_buffer(session_id)
        return diagnosis
