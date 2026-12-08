"""Thí nghiệm 2: tần số cắt thấp hơn 5 Hz và ngưỡng phát hiện chạm đất (chỉ tập DEV, CV lặp 3 lần)."""
import json, sys, time
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import joblib
from gait_data import gait_features, gait_features_ext, holdout_split, load_recordings, prepare_signal
from improve_features import CACHE, OUT, cv_eval


def feats(recs, cutoff, kind, thr):
    key = CACHE / f"feat2_{kind}_{cutoff}_{thr}.joblib"
    if key.exists():
        return joblib.load(key)
    fn = partial(gait_features if kind == "base" else gait_features_ext, thr_frac=thr)
    out = {(r.file, "R"): fn(prepare_signal(r.right, 100, cutoff, "p99"))[None, :] for r in recs}
    joblib.dump(out, key)
    return out


recs = load_recordings()
dev, _ = holdout_split(recs)
res = {}
for kind in ("base", "ext"):
    for cutoff in (2.0, 3.0, 4.0, 5.0):
        for thr in (0.1, 0.15, 0.2, 0.3):
            t0 = time.time()
            m, sd, pooled = cv_eval(recs, dev, feats(recs, cutoff, kind, thr), False)
            name = f"{kind}@{cutoff:g}Hz thr={thr}"
            res[name] = {"fold_auc_mean": m, "fold_auc_std": sd, "pooled_auc": pooled}
            print(f"{name:26s} AUC fold {m:.4f} ± {sd:.4f} | pooled {pooled:.4f} ({time.time() - t0:.0f}s)", flush=True)
(OUT / "improve_features2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
