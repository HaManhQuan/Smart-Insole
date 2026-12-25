"""
schemas.py — Pydantic Schemas
==============================
Định nghĩa tất cả data models cho FastAPI:
  - Request bodies  (dữ liệu client gửi lên)
  - Response models (dữ liệu server trả về)
  - DB row models   (ánh xạ từ PostgreSQL)

Import trong routers:
    from app.models.schemas import Patient, SessionCreate, PredictionResponse, ...

Quy ước đặt tên:
  XxxCreate   → body khi POST (tạo mới)
  XxxUpdate   → body khi PATCH (cập nhật một phần)
  XxxResponse → response trả về client (có id, timestamps)
  Xxx         → internal / DB row model
"""

from __future__ import annotations

from datetime import datetime
from enum import IntEnum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class GaitLabel(IntEnum):
    NORMAL     = 0
    PARKINSON  = 1
    UNCERTAIN  = -1   # confidence < threshold

    @classmethod
    def label_name(cls, value: int) -> str:
        mapping = {0: "Normal", 1: "Parkinson", -1: "Uncertain"}
        return mapping.get(value, "Unknown")

from enum import Enum
class SessionStatus(str):
    ACTIVE    = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


# ---------------------------------------------------------------------------
# Patient
# ---------------------------------------------------------------------------

class PatientCreate(BaseModel):
    """Body khi POST /patients — tạo bệnh nhân mới."""
    full_name:   str            = Field(..., min_length=2, max_length=120, examples=["Nguyễn Văn A"])
    birth_year:  int            = Field(..., ge=1900, examples=[1955])
    gender:      str            = Field(..., pattern="^(male|female|other)$")
    phone:       Optional[str]  = Field(None, max_length=20)
    notes:       Optional[str]  = Field(None, max_length=500)

    @field_validator("full_name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        return v.strip()

    @field_validator("birth_year")
    @classmethod
    def not_in_future(cls, v: int) -> int:
        if v > datetime.now().year:
            raise ValueError("Năm sinh không được lớn hơn năm hiện tại")
        return v


class PatientResponse(BaseModel):
    """Response trả về sau khi tạo hoặc GET /patients/{id}."""
    id:          int
    full_name:   str
    birth_year:  int
    gender:      str
    phone:       Optional[str]
    notes:       Optional[str]
    created_at:  datetime

    model_config = {"from_attributes": True}   # cho phép từ SQLAlchemy ORM object


class PatientListResponse(BaseModel):
    """Response cho GET /patients — danh sách có phân trang."""
    total:    int
    page:     int
    per_page: int
    items:    list[PatientResponse]


# ---------------------------------------------------------------------------
# Session (phiên khám)
# ---------------------------------------------------------------------------

class SessionCreate(BaseModel):
    """Body khi POST /sessions — bắt đầu phiên đo mới."""
    patient_id:  int  = Field(..., gt=0)
    notes:       Optional[str] = Field(None, max_length=300)


WALK_SPEED_MIN, WALK_SPEED_MAX = 0.1, 3.0     # m/s — ngoài khoảng này coi như đo sai


class SessionEnd(BaseModel):
    """Body khi PATCH /sessions/{id}/end (và payload của WebSocket session_end) — kết thúc phiên."""
    notes: Optional[str] = Field(None, max_length=300)
    walk_speed_mps: Optional[float] = Field(
        None, ge=WALK_SPEED_MIN, le=WALK_SPEED_MAX, examples=[1.05],
        description="Tốc độ đi thường (m/s) từ bài đi bộ 10 mét. Có → kết luận bằng lót giày + tốc độ đi.",
    )


class SessionResponse(BaseModel):
    """Response cho session."""
    id:           int
    patient_id:   int
    status:       str
    notes:        Optional[str]
    started_at:   datetime
    ended_at:     Optional[datetime]
    duration_sec: Optional[float]   # tính từ started_at → ended_at
    diagnosis:    Optional[str] = None   # nhãn chẩn đoán nếu phiên đã có báo cáo

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Sensor Data
# ---------------------------------------------------------------------------

SENSOR_MAX_MV = 3300   # cả 4 kênh là điện áp mV (firmware v2)


class SensorWindow(BaseModel):
    """
    Một đoạn tín hiệu liên tục 50 Hz × 4 cảm biến (đơn vị mV, 0–3300).
    Gửi từ frontend → POST /sessions/{id}/data (lưu InfluxDB) hoặc POST /predict
    (dự đoán cả đoạn — cần ≥ ~20 s tín hiệu).

    s1: ụ ngón cái (ADC nội) | s2: ngón cái (ADS1115) | s3: ụ ngón út | s4: gót chân
    """
    session_id:  int
    window_id:   int                       = Field(..., ge=0)
    timestamp:   datetime
    s1:          list[float]               = Field(..., min_length=1, max_length=200_000)
    s2:          list[float]               = Field(..., min_length=1, max_length=200_000)
    s3:          list[float]               = Field(..., min_length=1, max_length=200_000)
    s4:          list[float]               = Field(..., min_length=1, max_length=200_000)

    @model_validator(mode="after")
    def check_sensor_ranges(self) -> SensorWindow:
        if not (len(self.s1) == len(self.s2) == len(self.s3) == len(self.s4)):
            raise ValueError("4 kênh phải có cùng số mẫu")
        for name, values in [("s1", self.s1), ("s2", self.s2), ("s3", self.s3), ("s4", self.s4)]:
            if any(v < 0 or v > SENSOR_MAX_MV for v in values):
                raise ValueError(f"Sensor {name}: giá trị ngoài range [0, {SENSOR_MAX_MV}] mV")
        return self

    def to_numpy(self):
        """Chuyển 4 list → numpy array (T, 4)."""
        import numpy as np
        return np.column_stack([self.s1, self.s2, self.s3, self.s4]).astype(np.float32)


class SensorReading(BaseModel):
    """1 mẫu BLE (50 Hz) gửi qua WebSocket. Đơn vị mV."""
    s1: float = Field(..., ge=0, le=SENSOR_MAX_MV)
    s2: float = Field(..., ge=0, le=SENSOR_MAX_MV)
    s3: float = Field(..., ge=0, le=SENSOR_MAX_MV)
    s4: float = Field(..., ge=0, le=SENSOR_MAX_MV)
    ts: float = Field(..., description="Unix timestamp (ms)")


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """Body khi POST /predict — gửi 1 window để inference ngay."""
    session_id: int  = Field(..., gt=0)
    window:     SensorWindow


class WindowPrediction(BaseModel):
    """Ước lượng TẠM THỜI trong lúc đo, tính trên toàn bộ tín hiệu đã nhận đến lúc đó.
    window_id = số thứ tự lần cập nhật."""
    window_id:     int
    label:         str    = Field(..., examples=["Parkinson"])
    label_index:   int    = Field(..., ge=-1, le=1)
    confidence:    float  = Field(..., ge=0.0, le=1.0)
    is_uncertain:  bool                # chưa đủ dữ liệu (< 30 s / < 10 bước) hoặc P nằm trong vùng chưa chắc chắn
    probabilities: dict[str, float]   # {"Normal": 0.2, "Parkinson": 0.8}
    duration_sec:  Optional[float] = None
    n_strides:     Optional[int]   = None


class SessionDiagnosis(BaseModel):
    """
    Kết quả cuối phiên — mô hình v2 quyết định ở MỨC PHIÊN:
      prob_parkinson = w·prob_nn + (1−w)·prob_features, so với threshold.
    vote_distribution / total_windows / confident_windows giữ lại để tương thích giao diện:
    đếm các cửa sổ (bước 1 s) theo xác suất của mạng nơ-ron (≥ 0.5 → Parkinson).
    """
    diagnosis:         str    = Field(..., examples=["Parkinson"])
    label_index:       int    = Field(..., ge=-1, le=1)
    confidence_mean:   float  = Field(..., ge=0.0, le=1.0)
    vote_distribution: dict[str, int]   # {"Normal": 12, "Parkinson": 45}
    total_windows:     int
    confident_windows: int
    confident_ratio:   float  = Field(..., ge=0.0, le=1.0)
    sufficient_data:   bool
    prob_parkinson:    Optional[float] = None
    prob_nn:           Optional[float] = None
    prob_features:     Optional[float] = None
    threshold:         Optional[float] = None
    uncertain_delta:   Optional[float] = None    # "Uncertain" khi |prob_parkinson − threshold| < uncertain_delta
    prob_insole:       Optional[float] = None    # xác suất chỉ từ lót giày
    walk_speed_mps:    Optional[float] = None    # tốc độ đi 10 mét đã dùng (m/s)
    decision_method:   Optional[str]   = None    # "insole" | "insole+speed"
    duration_sec:      Optional[float] = None
    n_strides:         Optional[int]   = None
    gait:              dict[str, Optional[float]] = Field(default_factory=dict)


class PredictionResponse(BaseModel):
    """Response đầy đủ cho POST /predict."""
    session_id:       int
    window_prediction: WindowPrediction
    saved_to_db:      bool   # True nếu đã ghi vào PostgreSQL thành công


class SessionPredictionHistory(BaseModel):
    """Response cho GET /sessions/{id}/predictions — lịch sử tất cả window."""
    session_id:  int
    total:       int
    predictions: list[WindowPrediction]
    diagnosis:   Optional[SessionDiagnosis]   # None nếu session chưa kết thúc


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

class ReportCreate(BaseModel):
    """Body khi POST /reports — tạo báo cáo từ session đã hoàn thành."""
    session_id:       int  = Field(..., gt=0)
    doctor_notes:     Optional[str] = Field(None, max_length=1000)
    include_charts:   bool = True


class ReportResponse(BaseModel):
    """Response sau khi tạo report."""
    id:              int
    session_id:      int
    patient_id:      int
    patient_name:    str
    created_at:      datetime
    diagnosis:       str
    confidence_mean: float
    doctor_notes:    Optional[str]
    pdf_url:         Optional[str]   # URL để download PDF

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Model info (GET /model/info)
# ---------------------------------------------------------------------------

class ModelInfo(BaseModel):
    """Thông tin model đang chạy — expose qua API để bác sĩ biết model version."""
    model_path:             str
    confidence_threshold:   float
    classes:                list[str]
    input_shape:            list[int]
    n_parameters:           int
    eval_accuracy:          Optional[float]
    eval_roc_auc:           Optional[float]
    eval_macro_f1:          Optional[float]


# ---------------------------------------------------------------------------
# WebSocket messages
# ---------------------------------------------------------------------------

class WSMessageType(str):
    AUTH           = "auth"             # frontend → backend: token, message đầu tiên của phiên thuộc nhóm gia đình
    SENSOR_SAMPLE  = "sensor_sample"    # frontend → backend: 1 ADC sample
    WINDOW_RESULT  = "window_result"    # backend → frontend: kết quả 1 window
    SESSION_END    = "session_end"      # frontend → backend: kết thúc session
    DIAGNOSIS      = "diagnosis"        # backend → frontend: kết quả cuối
    ERROR          = "error"            # backend → frontend: lỗi


class WSIncoming(BaseModel):
    """Message từ frontend → backend qua WebSocket."""
    type:    str
    payload: dict   # SensorReading.model_dump() hoặc {} nếu SESSION_END


class WSOutgoing(BaseModel):
    """Message từ backend → frontend qua WebSocket."""
    type:    str
    payload: dict   # WindowPrediction.model_dump() hoặc SessionDiagnosis.model_dump()


# ---------------------------------------------------------------------------
# Error response chuẩn
# ---------------------------------------------------------------------------

class ErrorResponse(BaseModel):
    """Trả về khi có lỗi — FastAPI exception handler dùng schema này."""
    error:   str
    detail:  Optional[str] = None
    code:    Optional[int] = None


# ---------------------------------------------------------------------------
# Kiểm tra nhanh
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Tài khoản và nhóm gia đình (app điện thoại)
# ---------------------------------------------------------------------------

class _PhoneMixin(BaseModel):
    phone: str = Field(..., examples=["0912345678"])

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, v: str) -> str:
        digits = "".join(ch for ch in v if ch.isdigit())
        if not 9 <= len(digits) <= 15:
            raise ValueError("Số điện thoại phải có 9–15 chữ số")
        return digits


class UserRegister(_PhoneMixin):
    display_name: str = Field(..., min_length=1, max_length=60, examples=["Quân"])
    password:     str = Field(..., min_length=6, max_length=100)

    @field_validator("display_name")
    @classmethod
    def strip_display(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Tên hiển thị không được để trống")
        return v


class UserLogin(_PhoneMixin):
    password: str = Field(..., min_length=1, max_length=100)


class UserResponse(BaseModel):
    id:           int
    phone:        str
    display_name: str

    model_config = {"from_attributes": True}


class AuthResponse(BaseModel):
    token: str
    user:  UserResponse


class FamilyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=60, examples=["Gia đình Hà"])

    @field_validator("name")
    @classmethod
    def strip_family(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Tên nhóm không được để trống")
        return v


class FamilyJoin(BaseModel):
    code: str = Field(..., examples=["482913"])

    @field_validator("code")
    @classmethod
    def six_digits(cls, v: str) -> str:
        v = "".join(ch for ch in v if ch.isdigit())
        if len(v) != 6:
            raise ValueError("Mã mời gồm 6 chữ số")
        return v


class FamilyMemberResponse(BaseModel):
    user_id:      int
    display_name: str
    phone:        str
    role:         str
    is_me:        bool


class FamilyResponse(BaseModel):
    id:          int
    name:        str
    invite_code: str
    my_role:     str
    members:     list[FamilyMemberResponse]


class MeResponse(BaseModel):
    user:   UserResponse
    family: Optional[FamilyResponse] = None


class FamilyPatientUpdate(BaseModel):
    full_name:  Optional[str] = Field(None, min_length=2, max_length=120)
    birth_year: Optional[int] = Field(None, ge=1900)
    gender:     Optional[str] = Field(None, pattern="^(male|female|other)$")
    notes:      Optional[str] = Field(None, max_length=500)

    @field_validator("full_name")
    @classmethod
    def strip_name(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if v is not None else v

    @field_validator("birth_year")
    @classmethod
    def not_in_future(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v > datetime.now().year:
            raise ValueError("Năm sinh không được lớn hơn năm hiện tại")
        return v


class FamilyAttachItem(BaseModel):
    id:         int = Field(..., gt=0)
    full_name:  str
    birth_year: int


class FamilyAttach(BaseModel):
    patients: list[FamilyAttachItem] = Field(..., min_length=1, max_length=50)


if __name__ == "__main__":
    import json

    print("=== Kiểm tra schemas ===\n")

    # PatientCreate validation
    p = PatientCreate(
        full_name="  Nguyễn Văn A  ",
        birth_year=1955,
        gender="male",
        phone="0912345678",
    )
    assert p.full_name == "Nguyễn Văn A"   # strip đã chạy
    print("PatientCreate: OK —", p.model_dump())

    # SensorWindow validation + to_numpy
    import numpy as np
    window_data = {
        "session_id": 1,
        "window_id":  0,
        "timestamp":  datetime.now().isoformat(),
        "s1": [float(i * 30) for i in range(100)],     # mV
        "s2": [float(i * 20) for i in range(100)],
        "s3": [float(i * 10) for i in range(100)],
        "s4": [float(i * 33) for i in range(100)],
    }
    w = SensorWindow(**window_data)
    arr = w.to_numpy()
    assert arr.shape == (100, 4)
    assert arr.dtype == np.float32
    print("SensorWindow.to_numpy(): OK — shape", arr.shape)

    # SensorWindow range validation
    try:
        bad = SensorWindow(**{**window_data, "s1": [99999.0] * 100})   # s1 > 32767
        print("ERROR: should have raised ValidationError")
    except Exception as e:
        print("SensorWindow range check: OK — caught ValidationError")

    # SessionDiagnosis serialize
    diag = SessionDiagnosis(
        diagnosis="Parkinson",
        label_index=1,
        confidence_mean=0.847,
        vote_distribution={"Normal": 15, "Parkinson": 45},
        total_windows=70,
        confident_windows=60,
        confident_ratio=0.857,
        sufficient_data=True,
    )
    print("SessionDiagnosis: OK —", diag.model_dump_json(indent=2)[:80], "...")

    # GaitLabel helper
    assert GaitLabel.label_name(1) == "Parkinson"
    assert GaitLabel.label_name(-1) == "Uncertain"
    print("GaitLabel.label_name(): OK")

    print("\n=== Tất cả test PASSED ===")