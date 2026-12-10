"""
gait_data.py — Dữ liệu GaitPDB cho pipeline v2
===============================================
Thay thế phần đọc/tiền xử lý của preprocess.py (v1). Những điểm khác v1:

  * Ánh xạ cảm biến ĐÚNG vị trí theo format.txt của GaitPDB (v1 lấy nhầm L3/L4, L7/L8, L2):
        S1 ụ ngón cái = 7 | S2 ngón cái = 8 | S3 ụ ngón út = 6 | S4 gót = 1
    (đánh số 1–8 trong mỗi chân; chân phải = cột 9–16). Lót giày hiện tại là chân phải.
  * Chân trái có thể dùng làm dữ liệu huấn luyện bổ sung (cùng 4 vị trí giải phẫu,
    tương đương "lật gương" sang chân phải).
  * Chia dữ liệu THEO NGƯỜI. Chấm điểm mức người chỉ dùng bản ghi "_01" (đi bộ bình thường).
  * Chuẩn hóa theo từng bản ghi (= từng phiên khám) — làm y hệt được khi chạy thật.
  * Đặc trưng nhịp bước (stride/stance/swing, độ biến thiên...) cho mô hình đặc trưng.

Thứ tự kênh xuyên suốt: [S1, S2, S3, S4] = [ụ ngón cái, ngón cái, ụ ngón út, gót] —
trùng thứ tự byte trong gói BLE của firmware.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

RAW_DIR = Path("ml/data/raw/gaitpdb")
FS_RAW = 100
FS = 50                       # tần số lót giày
SENSOR_IDX = [7, 8, 6, 1]     # S1, S2, S3, S4 trong 1–8 của mỗi chân
CHANNELS = ["S1_mt1", "S2_toe", "S3_mt5", "S4_heel"]
TRIM_SEC = 3                  # bỏ vài giây đầu/cuối (khởi động / dừng)


@dataclass
class Recording:
    file: str
    subject: str
    study: str
    walk: int
    label: int                 # 1 = Parkinson, 0 = Normal
    right: np.ndarray          # (T, 4) Newton @100 Hz
    left: np.ndarray           # (T, 4)


@lru_cache(maxsize=1)
def load_recordings(raw_dir: str = str(RAW_DIR)) -> tuple[Recording, ...]:
    recs = []
    for f in sorted(Path(raw_dir).glob("*.txt")):
        m = re.match(r"^(Ga|Ju|Si)(Pt|Co)(\d+)_(\d+)\.txt$", f.name)
        if not m:
            continue
        d = pd.read_csv(f, sep=r"\s+", header=None, engine="python").values.astype(np.float32)
        if d.shape[1] < 17:
            continue
        d = d[TRIM_SEC * FS_RAW: len(d) - TRIM_SEC * FS_RAW]
        if len(d) < 20 * FS_RAW:          # bỏ bản ghi < 20 s
            continue
        recs.append(Recording(
            file=f.name, subject=f"{m.group(1)}{m.group(2)}{m.group(3)}", study=m.group(1),
            walk=int(m.group(4)), label=1 if m.group(2) == "Pt" else 0,
            right=d[:, [8 + i for i in SENSOR_IDX]], left=d[:, SENSOR_IDX],
        ))
    return tuple(recs)


# ---------------------------------------------------------------------------
# Tiền xử lý tín hiệu — dùng CHUNG cho huấn luyện và suy luận thời gian thực
# ---------------------------------------------------------------------------

def lowpass(x: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    if cutoff >= fs / 2:
        return x
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def norm_stats(x: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Trả (offset, scale) theo từng kênh, tính trên cả phiên/bản ghi."""
    if method == "p99":
        return np.zeros(x.shape[1], np.float32), np.percentile(x, 99, axis=0)
    if method == "minmax":
        lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        return lo, hi - lo
    if method == "zscore":
        return x.mean(axis=0), x.std(axis=0)
    raise ValueError(method)


def normalize(x: np.ndarray, method: str, stats=None) -> np.ndarray:
    off, sc = stats if stats is not None else norm_stats(x, method)
    y = (x - off) / np.maximum(sc, 1e-6)
    return np.clip(y, -5, 5) if method == "zscore" else np.clip(y, -0.2, 1.5)


def prepare_signal(x_raw: np.ndarray, fs_in: float, cutoff: float, norm: str) -> np.ndarray:
    """Lọc → giảm mẫu về 50 Hz → chuẩn hóa theo bản ghi. Trả (T, 4) float32 @50 Hz."""
    x = lowpass(x_raw.astype(np.float64), cutoff, fs_in)
    step = int(round(fs_in / FS))
    x = x[::step]
    return normalize(x, norm).astype(np.float32)


def windows(x: np.ndarray, win: int, stride: int) -> np.ndarray:
    n = (len(x) - win) // stride + 1
    if n <= 0:
        return np.empty((0, win, x.shape[1]), np.float32)
    idx = np.arange(win)[None, :] + stride * np.arange(n)[:, None]
    return x[idx]


# ---------------------------------------------------------------------------
# Đặc trưng nhịp bước (mức bản ghi / phiên)
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "stride_mean", "stride_std", "stride_cv", "stance_mean", "stance_cv", "swing_mean", "swing_cv",
    "stance_pct", "stance_pct_cv", "cadence", "n_strides_per_min",
    "heel_peak", "mt1_peak", "mt5_peak", "toe_peak", "fore_heel_ratio", "medial_lateral_ratio",
    "heel_to_toe_time", "heel_to_toe_cv", "peak_cv_heel", "peak_cv_fore",
    "mean_S1", "mean_S2", "mean_S3", "mean_S4", "std_S1", "std_S2", "std_S3", "std_S4",
    "dom_freq", "stride_dfa_proxy",
]


def gait_features(x: np.ndarray, fs: float = FS, thr_frac: float = 0.2) -> np.ndarray:
    """x: (T, 4) đã chuẩn hóa p99 (thang ~[0,1]), thứ tự S1,S2,S3,S4."""
    tot = x.clip(0).sum(axis=1)
    thr = thr_frac * np.percentile(tot, 95)
    contact = tot > thr
    # bỏ các đoạn quá ngắn (< 0.12 s) để tránh rung
    edges = np.flatnonzero(np.diff(contact.astype(np.int8)))
    on = [e + 1 for e in edges if not contact[e] and contact[e + 1]]
    off = [e + 1 for e in edges if contact[e] and not contact[e + 1]]
    hs = np.array(on, dtype=float)
    to = np.array(off, dtype=float)
    stride = np.diff(hs) / fs
    ok = (stride > 0.6) & (stride < 2.5)
    stance, swing, h2t, heel_pk, fore_pk, mt1_pk, mt5_pk, toe_pk = [], [], [], [], [], [], [], []
    for i in range(len(hs) - 1):
        if not ok[i]:
            continue
        a, b = int(hs[i]), int(hs[i + 1])
        t_off = to[(to > a) & (to < b)]
        if len(t_off) == 0:
            continue
        c = int(t_off[0])
        st, sw = (c - a) / fs, (b - c) / fs
        if st < 0.2 or sw < 0.1:
            continue
        stance.append(st); swing.append(sw)
        seg = x[a:c]
        heel_pk.append(seg[:, 3].max()); toe_pk.append(seg[:, 1].max())
        mt1_pk.append(seg[:, 0].max()); mt5_pk.append(seg[:, 2].max())
        fore_pk.append(seg[:, :3].max())
        h2t.append((np.argmax(seg[:, 1]) - np.argmax(seg[:, 3])) / fs)
    stride = stride[ok]

    def cv(v):
        v = np.asarray(v, float)
        return float(v.std() / v.mean()) if len(v) > 2 and v.mean() > 0 else np.nan

    def mean(v):
        return float(np.mean(v)) if len(v) else np.nan

    stance, swing = np.array(stance), np.array(swing)
    pct = stance / (stance + swing) if len(stance) else np.array([])
    dur_min = len(x) / fs / 60
    # proxy độ "nhớ dài hạn" của chuỗi stride: tương quan bậc 1 của stride time
    dfa = float(np.corrcoef(stride[:-1], stride[1:])[0, 1]) if len(stride) > 5 else np.nan
    spec = np.abs(np.fft.rfft(tot - tot.mean()))
    freqs = np.fft.rfftfreq(len(tot), 1 / fs)
    band = (freqs > 0.3) & (freqs < 3)
    dom = float(freqs[band][np.argmax(spec[band])]) if band.any() else np.nan
    heel_m, fore_m = mean(heel_pk), mean(fore_pk)
    return np.array([
        mean(stride), float(np.std(stride)) if len(stride) else np.nan, cv(stride),
        mean(stance), cv(stance), mean(swing), cv(swing), mean(pct), cv(pct),
        60 / mean(stride) if len(stride) else np.nan, len(stride) / dur_min,
        heel_m, mean(mt1_pk), mean(mt5_pk), mean(toe_pk),
        fore_m / heel_m if heel_m else np.nan,
        mean(mt1_pk) / mean(mt5_pk) if len(mt5_pk) and mean(mt5_pk) else np.nan,
        mean(h2t), cv(np.abs(h2t)), cv(heel_pk), cv(fore_pk),
        *x.mean(axis=0), *x.std(axis=0), dom, dfa,
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Đặc trưng mở rộng: tâm áp lực, kiểu tiếp đất, độ đều nhịp bước
# ---------------------------------------------------------------------------

# Tọa độ tương đối (mm) của 4 vùng đo theo GaitPDB, quy về chân phải: x dương = phía trong
SENSOR_XY = np.array([[300, 400], [500, 800], [700, 400], [500, -800]], dtype=float)
SENSOR_XY[:, 0] = 1000 - SENSOR_XY[:, 0] - 500          # S1 trong (+200), S2 0, S3 ngoài (−200), S4 0

EXTRA_FEATURE_NAMES = [
    "stride_cv_robust", "stride_rmssd", "stride_dfa", "stance_cv_robust", "swing_cv_robust",
    "cop_ap_range", "cop_ap_range_cv", "cop_ml_mean", "cop_ml_std", "cop_ml_cv", "cop_ap_speed",
    "heel_load_rate", "heel_load_rate_cv", "t_heel_peak", "t_fore_peak", "t_fore_peak_cv",
    "flatfoot_frac", "valley_ratio", "valley_ratio_cv", "stride_regularity", "stride_regularity_lag",
]
EXT_FEATURE_NAMES = FEATURE_NAMES + EXTRA_FEATURE_NAMES


def _dfa_alpha(s: np.ndarray) -> float:
    """Hệ số DFA α của chuỗi thời gian sải bước (độ “nhớ dài hạn”; giảm ở bệnh nhân PD)."""
    s = np.asarray(s, float)
    if len(s) < 24:
        return np.nan
    y = np.cumsum(s - s.mean())
    ns = np.unique(np.floor(np.logspace(np.log10(4), np.log10(len(s) // 4), 8)).astype(int))
    fl = []
    for n in ns:
        k = len(y) // n
        if k < 2:
            continue
        seg = y[: k * n].reshape(k, n)
        t = np.arange(n)
        res = [np.sqrt(np.mean((r - np.polyval(np.polyfit(t, r, 1), t)) ** 2)) for r in seg]
        fl.append((n, np.mean(res)))
    if len(fl) < 3:
        return np.nan
    n, f = np.array(fl).T
    return float(np.polyfit(np.log(n), np.log(f + 1e-12), 1)[0])


def gait_features_ext(x: np.ndarray, fs: float = FS, thr_frac: float = 0.2) -> np.ndarray:
    """31 đặc trưng cơ bản + 21 đặc trưng mở rộng. x: (T, 4) chuẩn hóa p99, thứ tự S1..S4."""
    base = gait_features(x, fs, thr_frac)
    tot = x.clip(0).sum(axis=1)
    thr = thr_frac * np.percentile(tot, 95)
    contact = tot > thr
    edges = np.flatnonzero(np.diff(contact.astype(np.int8)))
    hs = np.array([e + 1 for e in edges if not contact[e] and contact[e + 1]], float)
    to = np.array([e + 1 for e in edges if contact[e] and not contact[e + 1]], float)
    stride = np.diff(hs) / fs
    ok = (stride > 0.6) & (stride < 2.5)
    st_l, sw_l, ap_rng, ml_m, ap_spd, hl_rate, t_hp, t_fp, flat, valley = [], [], [], [], [], [], [], [], [], []
    w = x.clip(0)
    for i in range(len(hs) - 1):
        if not ok[i]:
            continue
        a, b = int(hs[i]), int(hs[i + 1])
        t_off = to[(to > a) & (to < b)]
        if len(t_off) == 0:
            continue
        c = int(t_off[0])
        st, sw = (c - a) / fs, (b - c) / fs
        if st < 0.2 or sw < 0.1:
            continue
        st_l.append(st); sw_l.append(sw)
        seg, n = w[a:c], c - a
        ssum = seg.sum(axis=1) + 1e-9
        cop = seg @ SENSOR_XY / ssum[:, None]
        ap_rng.append(cop[:, 1].max() - cop[:, 1].min())
        ml_m.append(cop[:, 0].mean())
        ap_spd.append((cop[-1, 1] - cop[0, 1]) / st)
        heel = seg[:, 3]
        k_hp = int(np.argmax(heel))
        hl_rate.append(heel[k_hp] / max(k_hp / fs, 1 / fs))
        t_hp.append(k_hp / n)
        fore = seg[:, :3].max(axis=1)
        t_fp.append(int(np.argmax(fore)) / n)
        flat.append(np.mean((heel > 0.2 * heel.max()) & (fore > 0.2 * fore.max())))
        tseg = ssum
        m1, m2 = int(0.15 * n), int(0.85 * n)
        if m2 - m1 > 3:
            p1, p2 = tseg[: n // 2].max(), tseg[n // 2:].max()
            valley.append(tseg[m1:m2].min() / max(min(p1, p2), 1e-9))
    stride = stride[ok]

    def cvr(v):
        v = np.asarray(v, float)
        return float(1.4826 * np.median(np.abs(v - np.median(v))) / np.median(v)) if len(v) > 4 and np.median(v) > 0 else np.nan

    def cv(v):
        v = np.asarray(v, float)
        return float(v.std() / abs(v.mean())) if len(v) > 2 and abs(v.mean()) > 1e-9 else np.nan

    def mean(v):
        return float(np.mean(v)) if len(v) else np.nan

    rmssd = float(np.sqrt(np.mean(np.diff(stride) ** 2)) / stride.mean()) if len(stride) > 3 else np.nan
    # độ đều nhịp bước: đỉnh tự tương quan của tổng lực tại độ trễ 1 sải bước
    z = tot - tot.mean()
    ac = np.correlate(z, z, "full")[len(z) - 1:] / (np.dot(z, z) + 1e-12)
    lo, hi = int(0.6 * fs), min(int(2.5 * fs), len(ac) - 1)
    if hi > lo:
        k = lo + int(np.argmax(ac[lo:hi])); reg, lag = float(ac[k]), k / fs
    else:
        reg = lag = np.nan
    extra = np.array([
        cvr(stride), rmssd, _dfa_alpha(stride), cvr(st_l), cvr(sw_l),
        mean(ap_rng), cv(ap_rng), mean(ml_m), float(np.std(ml_m)) if ml_m else np.nan, cv(np.abs(ml_m)), mean(ap_spd),
        mean(hl_rate), cv(hl_rate), mean(t_hp), mean(t_fp), cv(t_fp),
        mean(flat), mean(valley), cv(valley), reg, lag,
    ], dtype=np.float32)
    return np.concatenate([base, extra])


def segment_features(x: np.ndarray, fn, seg_sec: float = 60, hop_sec: float = 30, fs: float = FS) -> np.ndarray:
    """Đặc trưng trên các đoạn dài seg_sec (bước hop_sec). Bản ghi ngắn hơn → 1 đoạn = cả bản ghi."""
    seg, hop = int(seg_sec * fs), int(hop_sec * fs)
    if len(x) <= seg * 1.25:
        return fn(x)[None, :]
    starts = list(range(0, len(x) - seg + 1, hop))
    return np.stack([fn(x[s:s + seg]) for s in starts])


# ---------------------------------------------------------------------------
# Chia tập theo người
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_speeds(raw_dir: str = str(RAW_DIR)) -> dict[str, float]:
    """Tốc độ đi thường (m/s, cột Speed_01) theo người, từ demographics.txt của GaitPDB.
    File có dòng thừa cột → đọc thủ công theo số cột của tiêu đề."""
    lines = (Path(raw_dir) / "demographics.txt").read_text(encoding="latin-1").splitlines()
    hdr = [h.strip() for h in lines[0].split("\t") if h.strip()]
    i_id, i_sp = hdr.index("ID"), hdr.index("Speed_01")
    out = {}
    for ln in lines[1:]:
        r = ln.split("\t")
        if len(r) <= i_sp or not r[i_id].strip():
            continue
        try:
            v = float(r[i_sp])
        except ValueError:
            continue
        if np.isfinite(v):
            out[r[i_id].strip()] = v
    return out


def subject_table(recs) -> pd.DataFrame:
    rows = {}
    for r in recs:
        rows[r.subject] = (r.label, r.study)
    df = pd.DataFrame([(s, l, st) for s, (l, st) in rows.items()], columns=["subject", "label", "study"])
    return df.sort_values("subject").reset_index(drop=True)


def holdout_split(recs, test_frac: float = 0.2, seed: int = 2026) -> tuple[list[str], list[str]]:
    """Tách cố định một phần người làm TEST cuối cùng, phân tầng theo (nghiên cứu, nhãn)."""
    df = subject_table(recs)
    rng = np.random.default_rng(seed)
    test = []
    for _, grp in df.groupby(["study", "label"]):
        subs = grp["subject"].to_numpy().copy()
        rng.shuffle(subs)
        test += list(subs[: int(round(len(subs) * test_frac))])
    dev = sorted(set(df["subject"]) - set(test))
    return dev, sorted(test)


def group_folds(subjects: list[str], recs, k: int = 5, seed: int = 0) -> list[list[str]]:
    """Chia danh sách người thành k fold, phân tầng theo (nghiên cứu, nhãn)."""
    df = subject_table(recs)
    df = df[df["subject"].isin(subjects)]
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    i = 0
    for _, grp in df.groupby(["study", "label"]):
        subs = grp["subject"].to_numpy().copy()
        rng.shuffle(subs)
        for s in subs:
            folds[i % k].append(s); i += 1
    return folds
