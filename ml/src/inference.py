"""
inference.py — Suy luận thời gian thực (pipeline v2)
=====================================================
Được backend/app/services/ml_service.py import. Không phụ thuộc train/tune.

Khác v1:
  * Quyết định ở MỨC PHIÊN KHÁM (giống cách mô hình được chấm điểm khi huấn luyện),
    không bỏ phiếu từng cửa sổ 2 s.
  * Tiền xử lý DÙNG CHUNG với huấn luyện (gait_data.prepare_signal): đổi điện áp FSR
    sang đại lượng tỉ lệ lực → bỏ 3 s đầu/cuối → lọc thông thấp → chuẩn hóa theo phiên.
  * Ghép 2 mô hình: P = w·P_NN + (1−w)·P_đặc-trưng, so với ngưỡng chọn trên tập DEV.

Dùng:
    from inference import GaitInferenceEngine
    engine = GaitInferenceEngine("ml/models/v2")
    res = engine.predict_session(samples_mv)     # samples_mv: (T, 4) mV @ 50 Hz, thứ tự S1..S4
    res.to_dict()
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).parent))

from gait_data import FEATURE_NAMES, FS, TRIM_SEC, gait_features, gait_features_ext, prepare_signal, windows  # noqa: E402

log = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("ml/models/v2")
VCC_MV = 3300.0              # điện áp cầu phân áp 3.3V–FSR–ADC–10k–GND
MIN_SESSION_SEC = 30.0       # dưới mức này kết quả chỉ mang tính tham khảo
MIN_STRIDES = 10


def fsr_mv_to_force(x_mv: np.ndarray, vcc: float = VCC_MV) -> np.ndarray:
    """Điện áp trên điện trở 10 kΩ → đại lượng tỉ lệ với lực.

    V = Vcc·R/(R + R_fsr)  ⇒  độ dẫn của FSR  G = 1/R_fsr = V / (R·(Vcc − V)).
    Với FSR402, G xấp xỉ tuyến tính theo lực, nên G (bỏ hằng số R) gần với tín hiệu
    lực (Newton) của GaitPDB hơn là điện áp thô. Hằng số tỉ lệ không quan trọng vì sau
    đó tín hiệu được chuẩn hóa theo từng kênh.
    """
    v = np.clip(np.asarray(x_mv, np.float64), 0.0, 0.97 * vcc)
    return v / (vcc - v)


BASELINE_PCT = 2.0           # phân vị coi là mức "không tải" của từng kênh


def remove_baseline(force: np.ndarray, pct: float = BASELINE_PCT) -> np.ndarray:
    """Trừ mức nền của từng kênh (lực đè sẵn: lót giày cong, mép giày ép lên cảm biến...).

    Khi đi bộ, mỗi cảm biến đều có lúc không chịu tải (pha đu) → phân vị thấp của
    phiên ≈ mức nền. Trừ trong miền tỉ lệ lực (sau fsr_mv_to_force) là đúng vật lý: lực
    đè sẵn cộng thêm một hằng số vào lực. GaitPDB có nền ≈ 0 N nên bước này đưa tín hiệu
    lót giày về cùng dạng với dữ liệu huấn luyện.
    """
    base = np.percentile(force, pct, axis=0)
    return np.clip(force - base, 0.0, None)


@dataclass
class SessionResult:
    label: str                      # "Parkinson" | "Normal" | "Uncertain" | "Insufficient data"
    label_index: int                # 1 | 0 | -1 (Uncertain / Insufficient data)
    prob_parkinson: float           # xác suất dùng để quyết định (ghép lót giày, hoặc lót giày + tốc độ đi)
    prob_nn: float
    prob_features: float
    threshold: float
    uncertain_delta: float          # vùng chưa chắc chắn: |P − ngưỡng| < delta → "Uncertain"
    in_uncertain_band: bool
    confidence: float               # độ tin cậy vào nhãn đã chọn (0.5–1)
    duration_sec: float
    n_windows: int
    n_windows_parkinson: int        # số cửa sổ NN ≥ 0.5 (chỉ để tham khảo)
    n_strides: int
    sufficient_data: bool
    window_probs: list[float] = field(default_factory=list)
    gait: dict = field(default_factory=dict)
    prob_insole: float | None = None        # xác suất ghép chỉ từ lót giày (NN + đặc trưng)
    walk_speed_mps: float | None = None     # tốc độ đi 10 mét (m/s), nếu có
    decision_method: str = "insole"         # "insole" | "insole+speed"

    def to_dict(self) -> dict:
        return asdict(self)


class GaitInferenceEngine:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        import joblib
        import tensorflow as tf
        from gait_models import _augment_layer

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Không thấy {cfg_path} — chạy `python ml/src/tune.py final` trước")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        nn_files = self.cfg.get("nn_models", ["gait_nn.keras"])      # nhiều seed → lấy trung bình
        aug = _augment_layer()
        self.nns = [tf.keras.models.load_model(self.model_dir / f, custom_objects={"Augment": aug}, compile=False)
                    for f in nn_files]
        self.nn = self.nns[0]
        self.feat_fn = gait_features_ext if self.cfg.get("feature_set", "base") == "ext" else gait_features
        self.feat_thr = float(self.cfg.get("feature_thr", 0.2))
        self.feat_names = self.cfg.get("feature_names", FEATURE_NAMES)
        self.feat_model = joblib.load(self.model_dir / "gait_features.joblib")
        self.window = int(self.cfg["window"])
        self.w = float(self.cfg["ensemble_weight_nn"])
        self.threshold = float(self.cfg["threshold"])
        self.delta = float(self.cfg.get("uncertain_delta", 0.0))
        self.speed_model = self.cfg.get("speed_model")      # bộ kết hợp lót giày + tốc độ đi (tune.py speed)
        self._lock = threading.Lock()
        log.info("GaitInferenceEngine: window=%d w_nn=%.2f thr=%.3f", self.window, self.w, self.threshold)

    @property
    def min_samples(self) -> int:
        """Số mẫu tối thiểu để chạy được (2×3 s cắt bỏ + 1 cửa sổ + 1 s)."""
        return 2 * TRIM_SEC * FS + self.window + FS

    def speed_prob(self, p_insole: float, speed_mps: float) -> float:
        """Hồi quy logistic trên [logit P(lót giày), tốc độ m/s] (tham số từ config.json)."""
        m = self.speed_model
        pc = min(max(p_insole, 1e-4), 1 - 1e-4)
        x = np.array([np.log(pc / (1 - pc)), speed_mps])
        z = float(((x - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]) + m["intercept"])
        return 1.0 / (1.0 + np.exp(-z))

    def predict_session(self, samples_mv: np.ndarray, fs: float = FS,
                        walk_speed_mps: float | None = None) -> SessionResult:
        x = np.asarray(samples_mv, np.float64)
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError(f"Cần mảng (T, 4), nhận {x.shape}")
        if len(x) < self.min_samples:
            raise ValueError(f"Cần ≥ {self.min_samples} mẫu ({self.min_samples / FS:.0f} s), mới có {len(x)}")
        if fs != FS:
            raise ValueError(f"Lót giày phải lấy mẫu {FS} Hz")

        force = fsr_mv_to_force(x)
        force = force[TRIM_SEC * FS: len(force) - TRIM_SEC * FS]
        force = remove_baseline(force)

        sig = prepare_signal(force, FS, self.cfg["cutoff"], self.cfg["norm"])
        w = windows(sig, self.window, FS)                       # bước 1 s — giống lúc chấm điểm
        with self._lock:
            wp = (np.mean([m(w, training=False).numpy().ravel() for m in self.nns], axis=0)
                  if len(w) else np.array([0.5]))
        p_nn = float(wp.mean())

        fsig = prepare_signal(force, FS, self.cfg["feature_cutoff"], "p99")
        f = self.feat_fn(fsig, thr_frac=self.feat_thr)
        p_feat = float(self.feat_model.predict_proba(f[None, :])[0, 1])

        p_insole = self.w * p_nn + (1 - self.w) * p_feat
        use_speed = walk_speed_mps is not None and self.speed_model is not None
        if use_speed:      # có tốc độ đi 10 mét → bộ kết hợp, ngưỡng / vùng riêng
            p = self.speed_prob(p_insole, float(walk_speed_mps))
            thr, delta = float(self.speed_model["threshold"]), float(self.speed_model["uncertain_delta"])
        else:
            p, thr, delta = p_insole, self.threshold, self.delta
        n_strides = int(np.nan_to_num(f[FEATURE_NAMES.index("n_strides_per_min")]) * len(force) / FS / 60)
        dur = len(x) / FS
        sufficient = dur >= MIN_SESSION_SEC and n_strides >= MIN_STRIDES
        is_pd = p >= thr
        in_band = abs(p - thr) < delta
        gait = {k: (None if not np.isfinite(v) else round(float(v), 4))
                for k, v in zip(self.feat_names, f)
                if k in ("stride_mean", "stride_cv", "stance_pct", "swing_cv", "cadence", "fore_heel_ratio")}
        return SessionResult(
            label=("Insufficient data" if not sufficient else "Uncertain" if in_band
                   else "Parkinson" if is_pd else "Normal"),
            label_index=(1 if is_pd else 0) if sufficient and not in_band else -1,
            prob_parkinson=round(p, 4), prob_nn=round(p_nn, 4), prob_features=round(p_feat, 4),
            threshold=round(thr, 4), uncertain_delta=round(delta, 4), in_uncertain_band=bool(in_band),
            confidence=round(float(p if is_pd else 1 - p), 4),
            duration_sec=round(dur, 1), n_windows=int(len(wp)),
            n_windows_parkinson=int((wp >= 0.5).sum()), n_strides=n_strides, sufficient_data=bool(sufficient),
            window_probs=[round(float(v), 4) for v in wp], gait=gait,
            prob_insole=round(p_insole, 4), walk_speed_mps=(round(float(walk_speed_mps), 3) if use_speed else None),
            decision_method="insole+speed" if use_speed else "insole",
        )

    @property
    def model_info(self) -> dict:
        report = {}
        rp = Path("ml/experiments/tuning/final_report.json")
        if rp.exists():
            report = json.loads(rp.read_text(encoding="utf-8")).get("test_subject", {}).get("ensemble", {})
        return {
            "model_path": str(self.model_dir), "confidence_threshold": self.threshold,
            "classes": ["Normal", "Parkinson"], "input_shape": [self.window, 4],
            "n_parameters": int(sum(m.count_params() for m in self.nns)),
            "eval_accuracy": report.get("accuracy"), "eval_roc_auc": report.get("auc"),
            "eval_macro_f1": report.get("balanced_accuracy"),
        }


if __name__ == "__main__":
    # Kiểm tra nhanh trên 1 bản ghi GaitPDB (giả lập điện áp lót giày từ lực Newton)
    from gait_data import load_recordings
    logging.basicConfig(level=logging.INFO)
    eng = GaitInferenceEngine()
    for r in load_recordings()[:4]:
        f = r.right[::2]                                          # 100 → 50 Hz
        v = VCC_MV * f / (f + np.percentile(f, 99) + 1e-6)        # mô phỏng cầu phân áp FSR
        print(r.file, r.label, eng.predict_session(v).to_dict() | {"window_probs": "..."})
