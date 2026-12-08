"""Thí nghiệm 3: tổ hợp mô hình đặc trưng trên nhiều cấu hình trích đặc trưng lân cận
(tần số cắt × ngưỡng chạm đất) — giảm độ nhạy với tham số. Chỉ dùng tập DEV, CV 5-fold lặp 3 lần."""
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from sklearn.metrics import roc_auc_score

from gait_data import group_folds, holdout_split, load_recordings
from gait_models import build_feature_model
from functools import partial

import joblib

from gait_data import gait_features, gait_features_ext, prepare_signal
from improve_features import CACHE, OUT, RF


def feats(recs, cutoff, kind, thr):
    """Giống improve_features2.feats (dùng chung cache)."""
    key = CACHE / f"feat2_{kind}_{cutoff}_{thr}.joblib"
    if key.exists():
        return joblib.load(key)
    fn = partial(gait_features if kind == "base" else gait_features_ext, thr_frac=thr)
    out = {(r.file, "R"): fn(prepare_signal(r.right, 100, cutoff, "p99"))[None, :] for r in recs}
    joblib.dump(out, key)
    return out

recs = load_recordings()
dev, _ = holdout_split(recs)
labels = {r.subject: r.label for r in recs}

GRIDS = {
    "single 5Hz/0.2": [(5.0, 0.2)],
    "4-6Hz × 0.15-0.25 (9)": list(itertools.product((4.0, 5.0, 6.0), (0.15, 0.2, 0.25))),
    "4-5Hz × 0.15-0.3 (8)": list(itertools.product((4.0, 5.0), (0.15, 0.2, 0.25, 0.3))),
    "3-6Hz × 0.2 (4)": [(c, 0.2) for c in (3.0, 4.0, 5.0, 6.0)],
}
res = {}
for kind in ("base", "ext"):
    for name, grid in GRIDS.items():
        t0 = time.time()
        Fs = [feats(recs, c, kind, t) for c, t in grid]
        aucs, pooled = [], []
        for sd in (0, 1, 2):
            folds = group_folds(dev, recs, 5, sd)
            oof = {}
            for k in range(5):
                te = set(folds[k]); tr = set(dev) - te
                tr_recs = [r for r in recs if r.subject in tr]
                te_recs = [r for r in recs if r.subject in te and r.walk == 1]
                ps = []
                for F in Fs:
                    m = build_feature_model("rf", **RF).fit(np.concatenate([F[(r.file, "R")] for r in tr_recs]),
                                                            np.array([r.label for r in tr_recs]))
                    ps.append(m.predict_proba(np.concatenate([F[(r.file, "R")] for r in te_recs]))[:, 1])
                fold = dict(zip([r.subject for r in te_recs], np.mean(ps, axis=0)))
                s = sorted(fold)
                aucs.append(roc_auc_score([labels[i] for i in s], [fold[i] for i in s])); oof.update(fold)
            s = sorted(oof)
            pooled.append(roc_auc_score([labels[i] for i in s], [oof[i] for i in s]))
        key = f"{kind} | {name}"
        res[key] = {"fold_auc_mean": float(np.mean(aucs)), "fold_auc_std": float(np.std(aucs)), "pooled_auc": float(np.mean(pooled))}
        print(f"{key:34s} AUC fold {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | pooled {np.mean(pooled):.4f} ({time.time() - t0:.0f}s)", flush=True)
(OUT / "improve_features3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
