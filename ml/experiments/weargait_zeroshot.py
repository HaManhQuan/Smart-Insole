"""Thí nghiệm A — đánh giá mô hình hiện tại (ml/models/v2, huấn luyện trên GaitPDB) trên WearGait-PD,
không huấn luyện lại. Chạy: python ml/experiments/weargait_zeroshot.py  (từ gốc repo)."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml/src")
sys.stdout.reconfigure(encoding="utf-8")

from gait_data import FS, prepare_signal, windows          # noqa: E402
from inference import GaitInferenceEngine                  # noqa: E402
from gait_data import gait_features, FEATURE_NAMES          # noqa: E402
from gait_data import load_recordings as load_gaitpdb       # noqa: E402
from weargait_data import FS_RAW, RAW_DIR, load_recordings  # noqa: E402

OUT = Path("ml/experiments/results/weargait_zeroshot.json")


def score(eng, force100):
    """Giống predict_session nhưng nhận lực đã có (bỏ bước mV→N, cắt 3 s, trừ nền)."""
    sig = prepare_signal(force100, FS_RAW, eng.cfg["cutoff"], eng.cfg["norm"])
    w = windows(sig, eng.window, FS)
    p_nn = float(np.mean([m(w, training=False).numpy().ravel() for m in eng.nns])) if len(w) else np.nan
    fsig = prepare_signal(force100, FS_RAW, eng.cfg["feature_cutoff"], "p99")
    f = eng.feat_fn(fsig, thr_frac=eng.feat_thr)
    p_feat = float(eng.feat_model.predict_proba(np.nan_to_num(f)[None, :])[0, 1])
    p = p_feat if np.isnan(p_nn) else eng.w * p_nn + (1 - eng.w) * p_feat
    return p_nn, p_feat, p, len(w)


def metrics(y, p, thr, delta):
    y, p = np.asarray(y), np.asarray(p)
    conf = np.abs(p - thr) >= delta
    pred = p >= thr
    out = {"n": int(len(y)), "n_pd": int(y.sum()), "auc": round(float(roc_auc_score(y, p)), 3),
           "accuracy": round(float((pred == y).mean()), 3),
           "sensitivity": round(float(pred[y == 1].mean()), 3), "specificity": round(float((~pred)[y == 0].mean()), 3),
           "coverage": round(float(conf.mean()), 3)}
    if conf.any():
        out["accuracy_confident"] = round(float((pred[conf] == y[conf]).mean()), 3)
    return out


def cv_auc(X, y, seeds=5):
    """AUC kiểm định chéo 5 phần (mỗi người 1 bản ghi → chia theo người), RF trên 31 đặc trưng."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    a = [roc_auc_score(y, cross_val_predict(RandomForestClassifier(300, min_samples_leaf=3, random_state=s), X, y,
                                            cv=StratifiedKFold(5, shuffle=True, random_state=s),
                                            method="predict_proba")[:, 1]) for s in range(seeds)]
    return round(float(np.mean(a)), 3), round(float(np.std(a)), 3)


def within_dataset(recs):
    """WearGait tự nó có tách được PD / đối chứng không — so với cùng quy trình trên GaitPDB."""
    feats = lambda x: np.nan_to_num(gait_features(prepare_signal(x, 100, 5.0, "p99")))  # noqa: E731
    W = [r for r in recs if r.task == "SelfPace"]
    y = np.array([r.label for r in W])
    FR = np.array([feats(r.right) for r in W]); FL = np.array([feats(r.left) for r in W])
    G = [r for r in load_gaitpdb() if r.walk == 1]
    FG = np.array([feats(r.right) for r in G]); yg = np.array([r.label for r in G])
    i_cv, i_st = FEATURE_NAMES.index("stride_cv"), FEATURE_NAMES.index("stride_mean")
    med = lambda F, yy, i, k: round(float(np.median(F[yy == k, i])), 3)  # noqa: E731
    return {"weargait_right": cv_auc(FR, y), "weargait_both": cv_auc(np.hstack([FR, FL]), y),
            "gaitpdb_right": cv_auc(FG, yg),
            "stride_mean_median": {"weargait": [med(FR, y, i_st, 0), med(FR, y, i_st, 1)],
                                   "gaitpdb": [med(FG, yg, i_st, 0), med(FG, yg, i_st, 1)]},
            "stride_cv_median": {"weargait": [med(FR, y, i_cv, 0), med(FR, y, i_cv, 1)],
                                 "gaitpdb": [med(FG, yg, i_cv, 0), med(FG, yg, i_cv, 1)]}}


def updrs_gait(raw_dir=RAW_DIR):
    import pandas as pd
    f = raw_dir / "meta" / "PD - Demographic+Clinical - datasetV1.csv"
    d = pd.read_csv(f, header=None)
    d.columns = d.iloc[1]; d = d.iloc[2:]
    return dict(zip(d["Subject ID"], pd.to_numeric(d["MDSUPDRS_3-10"], errors="coerce")))


def main():
    eng = GaitInferenceEngine("ml/models/v2")
    sm = eng.speed_model
    rows = []
    recs = load_recordings()
    for r in recs:
        for side in ("right", "left"):
            p_nn, p_feat, p, nw = score(eng, getattr(r, side))
            ps = eng.speed_prob(p, r.speed) if np.isfinite(r.speed) else np.nan
            rows.append(dict(subject=r.subject, task=r.task, side=side, label=r.label, sec=len(r.right) / FS_RAW,
                             n_windows=nw, p_nn=p_nn, p_feat=p_feat, p_insole=p, speed=r.speed, p_speed=ps))
    res = {}
    for task in ("SelfPace", "HurriedPace"):
        for side in ("right", "left"):
            R = [x for x in rows if x["task"] == task and x["side"] == side]
            key = f"{task}_{side}"
            y = [x["label"] for x in R]
            res[key] = {"insole": metrics(y, [x["p_insole"] for x in R], eng.threshold, eng.delta),
                        "nn_only_auc": round(float(roc_auc_score(
                            [x["label"] for x in R if x["n_windows"]], [x["p_nn"] for x in R if x["n_windows"]])), 3),
                        "feat_only_auc": round(float(roc_auc_score(y, [x["p_feat"] for x in R])), 3),
                        "n_no_window": sum(1 for x in R if not x["n_windows"])}
            S = [x for x in R if np.isfinite(x["p_speed"])]
            if S:
                ys = [x["label"] for x in S]
                res[key]["insole_same_subset"] = metrics(ys, [x["p_insole"] for x in S], eng.threshold, eng.delta)
                res[key]["insole+speed"] = metrics(ys, [x["p_speed"] for x in S], sm["threshold"], sm["uncertain_delta"])
                res[key]["speed_only_auc(slow=PD)"] = round(float(roc_auc_score(ys, [-x["speed"] for x in S])), 3)
            print(key, json.dumps(res[key], ensure_ascii=False, indent=1))
    # thông tin bổ sung (bài tự chọn tốc độ, chân phải)
    R = [x for x in rows if x["task"] == "SelfPace" and x["side"] == "right"]
    co = [x for x in R if x["label"] == 0]
    g = updrs_gait()
    by_gait = {}
    for k in (0, 1, 2):
        pdk = [x for x in R if x["label"] == 1 and g.get(x["subject"], -1) >= k]
        by_gait[f"gait_item>={k}"] = {"n_pd": len(pdk), "auc": round(float(roc_auc_score(
            [1] * len(pdk) + [0] * len(co), [x["p_insole"] for x in pdk + co])), 3)}
    gi = [g.get(x["subject"]) for x in R if x["label"] == 1]
    spd = {k: [x["speed"] for x in R if x["label"] == k and np.isfinite(x["speed"])] for k in (0, 1)}
    extra = {"n_subjects": len(R), "n_pd": sum(x["label"] for x in R), "n_files_total": len(recs),
             "walk_sec_median": round(float(np.median([x["sec"] for x in R])), 1),
             "updrs_gait_counts": {str(k): int(sum(1 for v in gi if v == k)) for k in range(5)},
             "auc_by_updrs_gait": by_gait,
             "speed_mean": {"control": round(float(np.mean(spd[0])), 3), "pd": round(float(np.mean(spd[1])), 3),
                            "n_control": len(spd[0]), "n_pd": len(spd[1])},
             "within_dataset_cv_auc": within_dataset(recs)}
    print(json.dumps(extra, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps({"results": res, "extra": extra, "rows": rows}, ensure_ascii=False, indent=1, default=float),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
