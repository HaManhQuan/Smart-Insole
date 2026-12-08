"""
sensor_ablation.py — So sánh 4 cảm biến vs 8 cảm biến (1 chân / 2 chân) trên GaitPDB
=====================================================================================
Mục đích: trả lời câu hỏi "tăng từ 4 lên 8 FSR mỗi chân có cải thiện độ chính xác
nhiều không?" bằng một thí nghiệm công bằng:

  * Chia dữ liệu THEO NGƯỜI (StratifiedGroupKFold 5-fold) — không người nào vừa ở
    tập train vừa ở tập test.
  * Cùng tiền xử lý, cùng mô hình, cùng các fold cho mọi cấu hình; chỉ khác số kênh.
  * Báo cáo cả mức cửa sổ và mức NGƯỜI (trung bình xác suất mọi cửa sổ của người đó).

Cấu hình so sánh:
  R4   : chân phải, 4 cảm biến ở vị trí gần nhất với lót giày (gót, ụ ngón cái,
         ụ ngón út, ngón cái)
  R8   : chân phải, đủ 8 cảm biến
  LR4  : 2 chân × 4 cảm biến
  LR8  : 2 chân × 8 cảm biến

Chạy (từ thư mục gốc project):
    python ml/experiments/sensor_ablation.py
    python ml/experiments/sensor_ablation.py --configs R4 R8 --folds 5 --epochs 40

Kết quả: ml/experiments/results/sensor_ablation_<timestamp>.json + bảng tóm tắt in ra màn hình.
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

RAW_DIR = Path("ml/data/raw/gaitpdb")
OUT_DIR = Path("ml/experiments/results")

FS_RAW = 100          # Hz — GaitPDB
DOWNSAMPLE = 2        # 100 Hz -> 50 Hz (khớp lót giày)
WINDOW = 250          # 5 s @ 50 Hz
STRIDE = 100          # 2 s
TRIM_SEC = 5          # bỏ 5 s đầu/cuối mỗi bản ghi (bắt đầu/kết thúc đi)
SEED = 42

# Cột trong file GaitPDB: 0 = thời gian, 1–8 = L1–L8, 9–16 = R1–R8 (Newton)
# Vị trí cảm biến (file format.txt của GaitPDB), trục Y: âm = gót, dương = mũi.
#   1 (∓500,-800) gót | 2,3 sau-giữa | 4,5 giữa | 6,7 bàn trước (ngoài/trong) | 8 (∓500,800) mũi
# → 4 vị trí tương ứng lót giày:  S1 ụ ngón cái = 7, S2 ngón cái = 8, S3 ụ ngón út = 6, S4 gót = 1
FOUR = [7, 8, 6, 1]
EIGHT = [1, 2, 3, 4, 5, 6, 7, 8]


def col(foot: str, idx: int) -> int:
    return idx if foot == "L" else idx + 8


CONFIGS = {
    "R4":  [col("R", i) for i in FOUR],
    "R8":  [col("R", i) for i in EIGHT],
    "LR4": [col("L", i) for i in FOUR] + [col("R", i) for i in FOUR],
    "LR8": [col("L", i) for i in EIGHT] + [col("R", i) for i in EIGHT],
}


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------

def lowpass(x: np.ndarray, cutoff=20.0, fs=FS_RAW, order=4) -> np.ndarray:
    b, a = butter(order, cutoff / (fs / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def load_recordings(raw_dir: Path) -> list[dict]:
    """Đọc mọi file GaPt/GaCo/JuPt/... ; subject = phần trước dấu '_'."""
    recs = []
    for f in sorted(raw_dir.glob("*.txt")):
        m = re.match(r"^(Ga|Ju|Si)(Pt|Co)(\d+)_(\d+)\.txt$", f.name)
        if not m:
            continue
        data = pd.read_csv(f, sep=r"\s+", header=None, engine="python").values.astype(np.float32)
        if data.shape[1] < 17 or len(data) < (WINDOW * DOWNSAMPLE + 2 * TRIM_SEC * FS_RAW):
            continue
        recs.append({
            "file": f.name,
            "subject": f"{m.group(1)}{m.group(2)}{m.group(3)}",
            "label": 1 if m.group(2) == "Pt" else 0,
            "data": data,
        })
    return recs


def windows_for(rec: dict, cols: list[int]) -> np.ndarray:
    x = rec["data"][:, cols]
    x = x[TRIM_SEC * FS_RAW: len(x) - TRIM_SEC * FS_RAW]
    x = lowpass(x)[::DOWNSAMPLE]
    # Chuẩn hóa theo bản ghi, từng kênh: chia cho phân vị 99 (bền với gai nhiễu).
    # Cách này áp dụng được y hệt lúc chạy thật (thống kê của chính phiên khám).
    scale = np.percentile(x, 99, axis=0)
    x = np.clip(x / np.maximum(scale, 1e-6), 0.0, 1.5)
    n = (len(x) - WINDOW) // STRIDE + 1
    return np.stack([x[i * STRIDE: i * STRIDE + WINDOW] for i in range(n)]).astype(np.float32)


def build_dataset(recs: list[dict], cols: list[int]):
    X, y, g = [], [], []
    for r in recs:
        w = windows_for(r, cols)
        X.append(w); y += [r["label"]] * len(w); g += [r["subject"]] * len(w)
    return np.concatenate(X), np.array(y, dtype=np.int8), np.array(g)


# ---------------------------------------------------------------------------
# Mô hình — CNN 1D + BiGRU nhỏ (giống nhau cho mọi cấu hình)
# ---------------------------------------------------------------------------

def build_model(n_ch: int):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    l2 = regularizers.l2(1e-4)
    inp = layers.Input((WINDOW, n_ch))
    x = inp
    for f, k in [(32, 7), (64, 5), (64, 5)]:
        x = layers.Conv1D(f, k, padding="same", kernel_regularizer=l2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.GRU(32))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=l2)(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return m


def subject_metrics(p, y, g):
    subs = np.unique(g)
    ps = np.array([p[g == s].mean() for s in subs])
    ys = np.array([y[g == s][0] for s in subs])
    return float(((ps >= 0.5) == ys).mean()), float(roc_auc_score(ys, ps)), ps, ys


def run_fold(Xtr, ytr, gtr, Xte, yte, gte, epochs, seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    # Tập validation nội bộ cũng tách theo người (để early stopping không "nhìn" test)
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_i, va_i = next(inner.split(Xtr, ytr, gtr))
    cw = {c: len(ytr[tr_i]) / (2 * np.sum(ytr[tr_i] == c)) for c in (0, 1)}
    model = build_model(Xtr.shape[2])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)]
    model.fit(Xtr[tr_i], ytr[tr_i], validation_data=(Xtr[va_i], ytr[va_i]), epochs=epochs,
              batch_size=64, class_weight=cw, callbacks=cbs, verbose=0)
    p = model.predict(Xte, batch_size=256, verbose=0).ravel()
    w_acc = float(((p >= 0.5) == yte).mean())
    w_auc = float(roc_auc_score(yte, p))
    s_acc, s_auc, _, _ = subject_metrics(p, yte, gte)
    return {"win_acc": w_acc, "win_auc": w_auc, "subj_acc": s_acc, "subj_auc": s_auc,
            "n_test_subjects": int(len(np.unique(gte)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # console Windows (cp1252) không in được tiếng Việt

    recs = load_recordings(RAW_DIR)
    subjects = {r["subject"]: r["label"] for r in recs}
    print(f"Bản ghi: {len(recs)} | Người: {len(subjects)} "
          f"(PD={sum(subjects.values())}, Control={len(subjects) - sum(subjects.values())})")

    # Fold chia theo NGƯỜI, dùng chung cho mọi cấu hình
    sub_names = np.array(sorted(subjects))
    sub_labels = np.array([subjects[s] for s in sub_names])
    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    folds = [set(sub_names[te]) for _, te in skf.split(sub_names, sub_labels, sub_names)]

    results = {}
    for name in args.configs:
        X, y, g = build_dataset(recs, CONFIGS[name])
        print(f"\n=== {name}: {X.shape[2]} kênh | {len(X)} cửa sổ ===")
        res = []
        for k, test_subs in enumerate(folds):
            te = np.isin(g, list(test_subs))
            t0 = time.time()
            r = run_fold(X[~te], y[~te], g[~te], X[te], y[te], g[te], args.epochs, SEED + k)
            r["sec"] = round(time.time() - t0, 1)
            res.append(r)
            print(f"  fold {k + 1}: win_acc={r['win_acc']:.3f} win_auc={r['win_auc']:.3f} "
                  f"subj_acc={r['subj_acc']:.3f} subj_auc={r['subj_auc']:.3f} ({r['sec']}s)")
        results[name] = res

    print("\n================ TÓM TẮT (trung bình ± độ lệch chuẩn qua các fold) ================")
    print(f"{'Cấu hình':<8} {'Kênh':>4} {'Acc cửa sổ':>14} {'AUC cửa sổ':>14} {'Acc người':>14} {'AUC người':>14}")
    summary = {}
    for name, res in results.items():
        row = {k: (float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res])))
               for k in ("win_acc", "win_auc", "subj_acc", "subj_auc")}
        summary[name] = row
        f = lambda k: f"{row[k][0]:.3f}±{row[k][1]:.3f}"
        print(f"{name:<8} {len(CONFIGS[name]):>4} {f('win_acc'):>14} {f('win_auc'):>14} {f('subj_acc'):>14} {f('subj_auc'):>14}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"sensor_ablation_{datetime.now():%y%m%d%H%M}.json"
    out.write_text(json.dumps({"settings": vars(args) | {"window": WINDOW, "stride": STRIDE},
                               "summary": summary, "folds": results}, indent=2), encoding="utf-8")
    print(f"\nĐã lưu: {out}")


if __name__ == "__main__":
    main()
