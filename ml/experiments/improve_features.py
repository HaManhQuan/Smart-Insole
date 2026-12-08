"""
improve_features.py — So sánh các cải tiến cho mô hình đặc trưng nhịp bước
===========================================================================
Chỉ dùng tập DEV (tập TEST không được đụng tới). Mỗi cấu hình được chấm bằng
kiểm định chéo 5-fold theo người, lặp lại với 3 cách chia fold khác nhau
(15 lần huấn luyện) → AUC mức người trung bình ± độ lệch chuẩn.

Cấu hình:
  base      : 31 đặc trưng, tính trên cả bản ghi (hiện tại)
  ext       : + 21 đặc trưng mở rộng (tâm áp lực, kiểu tiếp đất, độ đều nhịp bước, DFA...)
  *_seg     : huấn luyện trên các đoạn 60 s (bước 30 s), dự đoán = trung bình các đoạn
  *_left    : thêm dữ liệu chân trái (cùng 4 vị trí giải phẫu) vào tập huấn luyện

Chạy: python ml/experiments/improve_features.py
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from gait_data import (gait_features, gait_features_ext, group_folds, holdout_split, load_recordings,
                       prepare_signal, segment_features)
from gait_models import build_feature_model

OUT = Path("ml/experiments/results"); OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("ml/experiments/cache"); CACHE.mkdir(parents=True, exist_ok=True)
RF = dict(n_estimators=400, max_depth=5, min_samples_leaf=5, max_features=0.5)


def feats(recs, cutoff, kind, seg):
    key = CACHE / f"feat_{kind}_{cutoff}_{'seg' if seg else 'whole'}.joblib"
    if key.exists():
        return joblib.load(key)
    fn = gait_features if kind == "base" else gait_features_ext
    out = {}
    for r in recs:
        for foot, raw in (("R", r.right), ("L", r.left)):
            x = prepare_signal(raw, 100, cutoff, "p99")
            out[(r.file, foot)] = segment_features(x, fn) if seg else fn(x)[None, :]
    joblib.dump(out, key)
    return out


def cv_eval(recs, dev, F, use_left, kind="rf", params=RF, seeds=(0, 1, 2)):
    labels = {r.subject: r.label for r in recs}
    aucs, pooled = [], []
    for sd in seeds:
        folds = group_folds(dev, recs, 5, sd)
        oof = {}
        for k in range(5):
            te = set(folds[k]); tr = set(dev) - te
            X, y = [], []
            for r in recs:
                if r.subject in tr:
                    for foot in (("R", "L") if use_left else ("R",)):
                        f = F[(r.file, foot)]; X.append(f); y += [r.label] * len(f)
            m = build_feature_model(kind, **params).fit(np.concatenate(X), np.array(y))
            fold = {}
            for r in recs:
                if r.subject in te and r.walk == 1:
                    fold[r.subject] = float(m.predict_proba(F[(r.file, "R")])[:, 1].mean())
            s = sorted(fold)
            aucs.append(roc_auc_score([labels[i] for i in s], [fold[i] for i in s])); oof.update(fold)
        s = sorted(oof)
        pooled.append(roc_auc_score([labels[i] for i in s], [oof[i] for i in s]))
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(pooled))


def main():
    recs = load_recordings()
    dev, _test = holdout_split(recs)                      # TEST bị loại ra hoàn toàn
    res = {}
    configs = []
    for cutoff in (5.0, 8.0):
        for kind in ("base", "ext"):
            for seg in (False, True):
                for left in (False, True):
                    configs.append((cutoff, kind, seg, left))
    for cutoff, kind, seg, left in configs:
        t0 = time.time()
        F = feats(recs, cutoff, kind, seg)
        name = f"{kind}{'_seg' if seg else ''}{'_left' if left else ''}@{cutoff:g}Hz"
        m, sd, pooled = cv_eval(recs, dev, F, left)
        res[name] = {"fold_auc_mean": m, "fold_auc_std": sd, "pooled_auc": pooled}
        print(f"{name:28s} AUC fold {m:.4f} ± {sd:.4f} | pooled {pooled:.4f} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "improve_features.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
