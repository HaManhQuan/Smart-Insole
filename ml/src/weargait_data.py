"""
weargait_data.py — Đọc bộ WearGait-PD (Sci Data 2026, Synapse syn52540892) về cùng dạng GaitPDB
================================================================================================
Lót giày Moticon OpenGo: 16 cảm biến áp suất mỗi chân, 100 Hz. Vị trí từng cảm biến được suy ra
bằng hồi quy CoP·Σp = Σ pᵢ·xyᵢ trên dữ liệu (R = 0,999, hai chân cùng bố cục):

    S1 ụ ngón cái = 9 | S2 ngón cái = 14 | S3 ụ ngón út = 12 + 13 | S4 gót = 1 + 2

Bài SelfPace / HurriedPace: 4 lượt đi ~5–6 s xen các lần quay đầu ngoài thảm. Chỉ giữ các đoạn
GeneralEvent == "Walk" rồi nối lại (~20–25 s đi thật mỗi bài). Tốc độ đi lấy từ thảm PKMAS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("ml/data/raw/weargait")
CACHE = Path("ml/data/processed/weargait.npz")
FS_RAW = 100
REGIONS = [[9], [14], [12, 13], [1, 2]]          # S1, S2, S3, S4 (đánh số 1–16 của Moticon)
TASKS = ("SelfPace", "HurriedPace")


@dataclass
class WGRecording:
    subject: str
    task: str
    label: int                 # 1 = Parkinson, 0 = đối chứng
    right: np.ndarray          # (T, 4) @100 Hz, chỉ các đoạn đi
    left: np.ndarray
    n_segments: int
    speed: float               # m/s từ PKMAS (nan nếu không có)


def _regions(df: pd.DataFrame, side: str) -> np.ndarray:
    return np.stack([df[[f"{side}Pressure{i}" for i in g]].sum(axis=1).to_numpy(np.float32)
                     for g in REGIONS], axis=1)


def read_file(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    cols = ["GeneralEvent"] + [f"{s}Pressure{i}" for s in "LR" for g in REGIONS for i in g]
    header = pd.read_csv(path, nrows=0).columns
    if not set(cols) <= set(header):                     # vài người không có lót giày
        return np.empty((0, 4), np.float32), np.empty((0, 4), np.float32), 0
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    num = df.columns[1:]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    walk = (df["GeneralEvent"] == "Walk").to_numpy()
    seg_id = np.cumsum(np.r_[True, walk[1:] != walk[:-1]])
    parts_r, parts_l, n = [], [], 0
    for s in np.unique(seg_id[walk]):
        seg = df[seg_id == s]
        seg = seg[seg[num].notna().all(axis=1)]          # bỏ NaN đệm ở đầu/cuối
        if len(seg) < 2 * FS_RAW:
            continue
        parts_r.append(_regions(seg, "R")); parts_l.append(_regions(seg, "L")); n += 1
    if not parts_r:
        return np.empty((0, 4), np.float32), np.empty((0, 4), np.float32), 0
    return np.concatenate(parts_r), np.concatenate(parts_l), n


def load_speeds(raw_dir: Path = RAW_DIR) -> dict[tuple[str, str], float]:
    f = next((raw_dir / "meta").glob("PKMAS*.csv"))
    k = pd.read_csv(f).iloc[1:]
    k["Task"] = k["Task"].astype(str).str.strip()
    k["v"] = pd.to_numeric(k["Velocity (cm./sec.)"], errors="coerce") / 100
    k = k.dropna(subset=["v"])
    return {(r["Participant ID"], r["Task"]): float(r["v"]) for _, r in k.iterrows()}


def build_cache(raw_dir: Path = RAW_DIR, out: Path = CACHE) -> None:
    speeds = load_speeds(raw_dir)
    data = {}
    meta = []
    for grp, label in (("PD", 1), ("CO", 0)):
        for f in sorted((raw_dir / grp).glob("*.csv")):
            subj, task = f.stem.rsplit("_", 1)
            if task not in TASKS:
                continue
            r, l, n = read_file(f)
            if n == 0:
                print(f"{f.name}: không có lót giày / đoạn đi — bỏ", flush=True)
                continue
            key = f"{subj}_{task}"
            data[f"{key}__R"], data[f"{key}__L"] = r, l
            meta.append((subj, task, label, n, speeds.get((subj, task), np.nan)))
            print(f"{key}: {len(r) / FS_RAW:.1f} s, {n} đoạn", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = np.array(meta, dtype=object)
    np.savez_compressed(out, meta=m, **data)


def load_recordings(cache: Path = CACHE) -> list[WGRecording]:
    z = np.load(cache, allow_pickle=True)
    recs = []
    for subj, task, label, n, sp in z["meta"]:
        key = f"{subj}_{task}"
        recs.append(WGRecording(subj, task, int(label), z[f"{key}__R"], z[f"{key}__L"], int(n), float(sp)))
    return recs


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    build_cache()
