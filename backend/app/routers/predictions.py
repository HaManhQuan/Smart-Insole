"""
predictions.py — Router ML Inference
======================================
POST /api/v1/predict          ← nhận 1 đoạn tín hiệu (≥ 20 s) → dự đoán → lưu DB
GET  /api/v1/model/info       ← thông tin model đang chạy
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.models.schemas import (
    PredictionRequest,
    PredictionResponse,
    ModelInfo,
    WindowPrediction,
    ErrorResponse,
)
from app.services.db_service import (
    get_db,
    get_session_by_id,
    save_prediction,
)
from app.routers.auth import family_scope
from app.services.family_service import can_access
from app.services.ml_service import ml_service

router = APIRouter(tags=["predictions"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict 1 window sensor",
    responses={
        404: {"model": ErrorResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse, "description": "Model chưa sẵn sàng"},
    },
)
async def predict_window(
    body: PredictionRequest,
    db:   Session = Depends(get_db),
    family_id: int | None = Depends(family_scope),
):
    """
    Dự đoán trên MỘT ĐOẠN tín hiệu liên tục (mV, 50 Hz) — cần ≥ ~20 s.
    Mô hình v2 cho kết quả mức phiên nên đoạn càng dài càng tin cậy (khuyến nghị ≥ 60 s).
    Kết quả được lưu như một lần cập nhật của phiên.
    """
    if not ml_service.is_ready():
        raise HTTPException(status_code=503, detail="ML model chưa sẵn sàng. Kiểm tra logs để biết thêm.")

    session = get_session_by_id(db, body.session_id)
    if not session or not can_access(session.patient, family_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy session id={body.session_id}")
    if session.status != "active":
        raise HTTPException(status_code=400, detail=f"Session id={body.session_id} đã kết thúc")
    if body.window.session_id != body.session_id:
        raise HTTPException(status_code=400, detail="session_id trong body và window không khớp")

    x = body.window.to_numpy()
    need = ml_service.min_samples()
    if len(x) < need:
        raise HTTPException(status_code=400,
                            detail=f"Cần ít nhất {need} mẫu ({need / 50:.0f} s), nhận {len(x)}")

    r = await ml_service.predict_array(x)
    is_pd = r.prob_parkinson >= r.threshold
    band = r.in_uncertain_band
    prediction = WindowPrediction(
        window_id=body.window.window_id, label="Uncertain" if band else "Parkinson" if is_pd else "Normal",
        label_index=-1 if band else 1 if is_pd else 0, confidence=r.confidence,
        is_uncertain=band or not r.sufficient_data,
        probabilities={"Normal": round(1 - r.prob_parkinson, 4), "Parkinson": r.prob_parkinson},
        duration_sec=r.duration_sec, n_strides=r.n_strides,
    )

    saved = False
    try:
        save_prediction(db, session_id=body.session_id, pred=prediction)
        saved = True
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).error("Lỗi lưu prediction vào DB: %s", e)

    return PredictionResponse(session_id=body.session_id, window_prediction=prediction, saved_to_db=saved)


@router.get(
    "/model/info",
    response_model=ModelInfo,
    summary="Thông tin model đang chạy",
)
def get_model_info():
    """
    Metadata mô hình v2: AUC / accuracy / balanced accuracy trên tập TEST giữ riêng, ngưỡng quyết định.
    Dùng để hiển thị trong dashboard của bác sĩ.
    """
    info = ml_service.model_info
    return ModelInfo(
        model_path           = info.get("model_path", ""),
        confidence_threshold = info.get("confidence_threshold", 0.70),
        classes              = info.get("classes", []),
        input_shape          = info.get("input_shape", []),
        n_parameters         = info.get("n_parameters", 0),
        eval_accuracy        = info.get("eval_accuracy"),
        eval_roc_auc         = info.get("eval_roc_auc"),
        eval_macro_f1        = info.get("eval_macro_f1"),
    )