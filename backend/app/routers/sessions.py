"""
sessions.py — Router phiên khám
=================================
POST  /api/v1/sessions                       ← bắt đầu phiên mới
GET   /api/v1/sessions/{id}                  ← chi tiết phiên
PATCH /api/v1/sessions/{id}/end              ← kết thúc phiên + tổng hợp chẩn đoán
POST  /api/v1/sessions/{id}/data             ← ghi batch sensor window vào InfluxDB
GET   /api/v1/sessions/{id}/predictions      ← lịch sử predict của phiên
GET   /api/v1/sessions/{id}/diagnosis        ← chẩn đoán tổng hợp
"""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.models.schemas import (
    SessionCreate,
    SessionEnd,
    SessionResponse,
    SensorWindow,
    SessionDiagnosis,
    SessionPredictionHistory,
    WindowPrediction,
    ErrorResponse,
)
from app.services.db_service import (
    get_db,
    get_influx,
    create_session,
    get_session_by_id,
    get_patient,
    get_predictions_by_session,
    InfluxDBService,
)
from app.routers.auth import family_scope
from app.services.family_service import can_access
from app.services.ml_service import ml_service
from app.services.session_service import SessionNotFound, finalize_session, report_to_diagnosis

router = APIRouter(prefix="/sessions", tags=["sessions"])


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def session_or_404(session_id: int, db: Session, family_id: int | None):
    """Phiên của hồ sơ gia đình chỉ thành viên nhóm thấy; người khác nhận 404 như không tồn tại."""
    s = get_session_by_id(db, session_id)
    if not s or not can_access(s.patient, family_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy session id={session_id}")
    return s


def session_response(s) -> SessionResponse:
    return SessionResponse(
        id=s.id, patient_id=s.patient_id, status=s.status, notes=s.notes,
        started_at=s.started_at, ended_at=s.ended_at, duration_sec=s.duration_sec,
        diagnosis=s.report.diagnosis if s.report is not None else None,
    )


def _pred_from_row(r) -> WindowPrediction:
    return WindowPrediction(
        window_id=r.window_id, label=r.label, label_index=r.label_index,
        confidence=r.confidence, is_uncertain=r.is_uncertain,
        probabilities={"Normal": r.prob_normal, "Parkinson": r.prob_parkinson},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bắt đầu phiên khám mới",
)
def start_session(
    body: SessionCreate,
    db:   Session = Depends(get_db),
    family_id: int | None = Depends(family_scope),
):
    # Kiểm tra bệnh nhân tồn tại
    patient = get_patient(db, body.patient_id)
    if not patient or not can_access(patient, family_id):
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy bệnh nhân id={body.patient_id}",
        )

    return session_response(create_session(db, body))


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    summary="Chi tiết phiên khám",
    responses={404: {"model": ErrorResponse}},
)
def get_session(session_id: int, db: Session = Depends(get_db),
    family_id: int | None = Depends(family_scope)):
    return session_response(session_or_404(session_id, db, family_id))


@router.patch(
    "/{session_id}/end",
    response_model=SessionDiagnosis,
    summary="Kết thúc phiên — tổng hợp chẩn đoán",
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
)
async def end_session_and_diagnose(
    session_id: int,
    body:       SessionEnd    = SessionEnd(),
    db:         Session       = Depends(get_db),
    family_id: int | None = Depends(family_scope),
):
    """
    Kết thúc phiên và chẩn đoán trên TOÀN BỘ tín hiệu của phiên.
    Idempotent: nếu phiên đã kết thúc (ví dụ qua WebSocket session_end) thì trả lại
    chẩn đoán đã lưu thay vì báo lỗi.
    """
    s = session_or_404(session_id, db, family_id)
    if s.status == "cancelled":
        raise HTTPException(status_code=400, detail=f"Session id={session_id} đã bị hủy")
    try:
        return await finalize_session(db, session_id, notes=body.notes, walk_speed_mps=body.walk_speed_mps)
    except SessionNotFound:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy session id={session_id}")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Không chẩn đoán được: {e}")


@router.post(
    "/{session_id}/data",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Ghi 1 window sensor vào InfluxDB",
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
)
def ingest_sensor_window(
    session_id: int,
    window:     SensorWindow,
    db:         Session          = Depends(get_db),
    family_id: int | None = Depends(family_scope),
    influx:     InfluxDBService  = Depends(get_influx),
):
    """
    Chế độ REST (không dùng WebSocket): frontend gửi từng đoạn tín hiệu.
    Ghi InfluxDB và thêm vào bộ đệm của phiên để PATCH /end chẩn đoán được.
    """
    s = session_or_404(session_id, db, family_id)
    if s.status != "active":
        raise HTTPException(
            status_code=400,
            detail=f"Session id={session_id} đã kết thúc, không nhận data mới",
        )

    buf = ml_service.get_buffer(session_id)
    for v in zip(window.s1, window.s2, window.s3, window.s4):
        buf.add(*v)

    influx.write_sensor_window(
        session_id = session_id,
        window_id  = window.window_id,
        timestamp  = window.timestamp,
        s1_values  = window.s1,
        s2_values  = window.s2,
        s3_values  = window.s3,
        s4_values  = window.s4,
    )
    # 204 No Content — không trả body


@router.get(
    "/{session_id}/predictions",
    response_model=SessionPredictionHistory,
    summary="Lịch sử predict của phiên",
    responses={404: {"model": ErrorResponse}},
)
def get_session_predictions(session_id: int, db: Session = Depends(get_db),
    family_id: int | None = Depends(family_scope)):
    session_or_404(session_id, db, family_id)
    rows = get_predictions_by_session(db, session_id)

    predictions = [_pred_from_row(r) for r in rows]
    s = get_session_by_id(db, session_id)
    return SessionPredictionHistory(
        session_id  = session_id,
        total       = len(predictions),
        predictions = predictions,
        diagnosis   = report_to_diagnosis(s.report) if s.report is not None else None,
    )


@router.get(
    "/{session_id}/diagnosis",
    response_model=SessionDiagnosis,
    summary="Chẩn đoán tổng hợp của phiên đã kết thúc",
    responses={404: {"model": ErrorResponse}, 400: {"model": ErrorResponse}},
)
def get_session_diagnosis(session_id: int, db: Session = Depends(get_db),
    family_id: int | None = Depends(family_scope)):
    s = session_or_404(session_id, db, family_id)
    if not s.report:
        raise HTTPException(
            status_code=400,
            detail="Session chưa có báo cáo — gọi PATCH /sessions/{id}/end trước",
        )
    return report_to_diagnosis(s.report)
