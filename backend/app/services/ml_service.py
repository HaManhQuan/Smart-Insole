"""
ml_service.py — Cầu nối giữa mô hình (ml/src/inference.py) và FastAPI
=====================================================================
Pipeline v2 quyết định ở MỨC PHIÊN KHÁM:
  * Mỗi phiên có một SessionBuffer giữ TOÀN BỘ tín hiệu (mV, 50 Hz).
  * Trong lúc đo, cứ LIVE_UPDATE_SEC giây chạy lại mô hình trên toàn bộ tín hiệu đã
    nhận → gửi ước lượng tạm thời (window_result).
  * Khi kết thúc: chạy mô hình một lần trên cả phiên → SessionDiagnosis → lưu báo cáo.
    finalize() có khóa theo phiên và idempotent: WebSocket session_end và
    PATCH /sessions/{id}/end gọi cùng hàm, gọi lần hai trả lại báo cáo đã lưu.

Routers chỉ import từ file này:
    from app.services.ml_service import ml_service
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

_ML_SRC = Path(__file__).parents[3] / "ml" / "src"
if str(_ML_SRC) not in sys.path:
    sys.path.insert(0, str(_ML_SRC))

from app.config import settings
from app.models.schemas import SessionDiagnosis, WindowPrediction

log = logging.getLogger(__name__)

MAX_KEPT_BUFFERS = 20          # số phiên chưa kết thúc giữ trong RAM (tránh rò bộ nhớ)


# ---------------------------------------------------------------------------
# Lazy-load engine (TensorFlow nặng, chỉ load khi cần)
# ---------------------------------------------------------------------------

_engine = None
_engine_error: Optional[str] = None
_engine_failed_at = 0.0
RETRY_LOAD_SEC = 60            # sau khi load lỗi, chờ 60 s mới thử lại (không load lại mỗi mẫu)


def _get_engine():
    global _engine, _engine_error, _engine_failed_at
    if _engine is None:
        if _engine_error and time.time() - _engine_failed_at < RETRY_LOAD_SEC:
            raise RuntimeError(f"Mô hình chưa sẵn sàng: {_engine_error}")
        try:
            from inference import GaitInferenceEngine
            _engine = GaitInferenceEngine(settings.MODEL_PATH)
            _engine_error = None
            log.info("GaitInferenceEngine loaded: %s", settings.MODEL_PATH)
        except Exception as e:  # noqa: BLE001
            _engine_error, _engine_failed_at = str(e), time.time()
            log.error("Không load được mô hình: %s", e)
            raise
    return _engine


# ---------------------------------------------------------------------------
# Bộ đệm tín hiệu của một phiên
# ---------------------------------------------------------------------------

class SessionBuffer:
    """Giữ toàn bộ mẫu của 1 phiên (dạng list các khối numpy để append nhanh)."""

    def __init__(self, session_id: int):
        self.session_id = session_id
        self._chunks: list[np.ndarray] = []
        self._pending: list[tuple[float, float, float, float]] = []
        self.n = 0
        self.updates = 0                # số lần đã gửi ước lượng tạm thời
        self._last_update_n = 0
        self.created = time.time()

    def add(self, s1: float, s2: float, s3: float, s4: float) -> None:
        self._pending.append((s1, s2, s3, s4))
        self.n += 1
        if len(self._pending) >= 500:
            self._chunks.append(np.asarray(self._pending, np.float32)); self._pending = []

    def to_numpy(self) -> np.ndarray:
        parts = self._chunks + ([np.asarray(self._pending, np.float32)] if self._pending else [])
        return np.concatenate(parts) if parts else np.empty((0, 4), np.float32)

    def due_for_update(self, every: int, min_samples: int) -> bool:
        return self.n >= min_samples and self.n - self._last_update_n >= every

    def mark_updated(self) -> None:
        self._last_update_n = self.n
        self.updates += 1


# ---------------------------------------------------------------------------
# Chuyển kết quả engine → schema
# ---------------------------------------------------------------------------

def _to_diagnosis(r) -> SessionDiagnosis:
    n_pd = r.n_windows_parkinson
    n_norm = r.n_windows - n_pd
    agree = n_pd if r.label_index == 1 else n_norm
    return SessionDiagnosis(
        diagnosis=r.label, label_index=r.label_index, confidence_mean=r.confidence,
        vote_distribution={"Normal": n_norm, "Parkinson": n_pd},
        total_windows=r.n_windows, confident_windows=agree,
        confident_ratio=agree / r.n_windows if r.n_windows else 0.0,
        sufficient_data=r.sufficient_data, prob_parkinson=r.prob_parkinson, prob_nn=r.prob_nn,
        prob_features=r.prob_features, threshold=r.threshold, uncertain_delta=r.uncertain_delta,
        duration_sec=r.duration_sec,
        n_strides=r.n_strides, gait=r.gait,
        prob_insole=r.prob_insole, walk_speed_mps=r.walk_speed_mps, decision_method=r.decision_method,
    )


def insufficient_diagnosis(n_samples: int, reason: str = "") -> SessionDiagnosis:
    if reason:
        log.info("Insufficient data: %s", reason)
    return SessionDiagnosis(
        diagnosis="Insufficient data", label_index=-1, confidence_mean=0.0, vote_distribution={},
        total_windows=0, confident_windows=0, confident_ratio=0.0, sufficient_data=False,
        duration_sec=round(n_samples / settings.SENSOR_SAMPLE_RATE_HZ, 1),
    )


# ---------------------------------------------------------------------------
# MLService
# ---------------------------------------------------------------------------

class MLService:
    def __init__(self):
        self._buffers: dict[int, SessionBuffer] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    # -------- bộ đệm phiên ------------------------------------------------
    def get_buffer(self, session_id: int) -> SessionBuffer:
        if session_id not in self._buffers:
            if len(self._buffers) >= MAX_KEPT_BUFFERS:          # bỏ phiên cũ nhất
                oldest = min(self._buffers.values(), key=lambda b: b.created)
                self._buffers.pop(oldest.session_id, None)
            self._buffers[session_id] = SessionBuffer(session_id)
        return self._buffers[session_id]

    def drop_buffer(self, session_id: int) -> None:
        self._buffers.pop(session_id, None)

    def lock(self, session_id: int) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())

    # -------- dự đoán -----------------------------------------------------
    def min_samples(self) -> int:
        return _get_engine().min_samples

    def live_due(self, buf: SessionBuffer) -> bool:
        """Đã đến lúc gửi ước lượng tạm thời chưa (False nếu mô hình chưa sẵn sàng)."""
        try:
            return buf.due_for_update(settings.LIVE_UPDATE_SEC * settings.SENSOR_SAMPLE_RATE_HZ,
                                      self.min_samples())
        except Exception:  # noqa: BLE001
            return False

    async def predict_array(self, samples_mv: np.ndarray, walk_speed_mps: Optional[float] = None):
        engine = _get_engine()
        t0 = time.perf_counter()
        res = await asyncio.to_thread(engine.predict_session, samples_mv, walk_speed_mps=walk_speed_mps)
        log.info("predict_session: %d mẫu → %s p=%.3f (%.0f ms)", len(samples_mv), res.label,
                 res.prob_parkinson, (time.perf_counter() - t0) * 1000)
        return res

    async def live_update(self, buf: SessionBuffer) -> Optional[WindowPrediction]:
        """Ước lượng tạm thời nếu đã đến lúc cập nhật; None nếu chưa."""
        every = settings.LIVE_UPDATE_SEC * settings.SENSOR_SAMPLE_RATE_HZ
        if not buf.due_for_update(every, self.min_samples()):
            return None
        r = await self.predict_array(buf.to_numpy())
        buf.mark_updated()
        p = r.prob_parkinson
        is_pd = p >= r.threshold
        band = r.in_uncertain_band
        return WindowPrediction(
            window_id=buf.updates - 1,
            label="Uncertain" if band else "Parkinson" if is_pd else "Normal",
            label_index=-1 if band else 1 if is_pd else 0,
            confidence=r.confidence, is_uncertain=band or not r.sufficient_data,
            probabilities={"Normal": round(1 - p, 4), "Parkinson": p},
            duration_sec=r.duration_sec, n_strides=r.n_strides,
        )

    async def diagnose(self, samples_mv: np.ndarray, walk_speed_mps: Optional[float] = None) -> SessionDiagnosis:
        if len(samples_mv) < self.min_samples():
            return insufficient_diagnosis(len(samples_mv), "phiên quá ngắn")
        return _to_diagnosis(await self.predict_array(samples_mv, walk_speed_mps))

    # -------- thông tin ---------------------------------------------------
    @property
    def model_info(self) -> dict:
        try:
            return _get_engine().model_info
        except Exception as e:  # noqa: BLE001
            return {"status": "unavailable", "error": str(e)}

    def is_ready(self) -> bool:
        try:
            _get_engine()
            return True
        except Exception:  # noqa: BLE001
            return False


ml_service = MLService()
