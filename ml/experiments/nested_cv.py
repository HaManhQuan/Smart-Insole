"""
nested_cv.py — Kiểm định chéo lồng (nested CV) trên toàn bộ 165 người
======================================================================
Mục đích: ước lượng hiệu năng đáng tin hơn tập TEST 34 người (đã bị xem nhiều lần).

  Vòng ngoài : 5 fold theo người trên TẤT CẢ người (phân tầng theo nghiên cứu × nhãn).
  Vòng trong : trên 4/5 còn lại —
                 * dò lại mô hình đặc trưng (Optuna, 40 cấu hình, 5-fold theo người),
                 * dự đoán ngoài fold của mạng nơ-ron (3 seed),
                 * chọn trọng số ghép, ngưỡng, vùng "chưa chắc chắn" (giống bước final).
               Huấn luyện lại trên 4/5, dự đoán 1/5 còn lại (chỉ bản ghi đi bộ thường _01).
  Cấu hình mạng nơ-ron được CỐ ĐỊNH = cấu hình tốt nhất của các lượt dò trước (dò lại
  trong từng fold quá tốn thời gian trên CPU) → kết quả có thể hơi lạc quan ở phần này.

Chạy lại được: mỗi fold ngoài xong được lưu vào ml/experiments/nested/fold_<k>.json.
Chạy: python ml/experiments/nested_cv.py
      python ml/experiments/nested_cv.py --resummarize   # chỉ tính lại quyết định từ dự đoán đã lưu
                                                         # (đổi quy tắc vùng / thêm tốc độ đi, không huấn luyện lại)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

import tune
from gait_data import group_folds, load_recordings, subject_table
from gait_models import build_feature_model

OUT = Path("ml/experiments/nested"); OUT.mkdir(parents=True, exist_ok=True)
OUTER_K, OUTER_SEED, INNER_SEED = 5, 11, 0
FEAT_TRIALS, NN_SEEDS = 40, 3


def run_fold(k, recs, outer, labels, nn_p):
    test_subs = set(outer[k])
    train_subs = sorted(s for i, f in enumerate(outer) if i != k for s in f)
    inner = group_folds(train_subs, recs, tune.K, INNER_SEED)
    t0 = time.time()

    # 1) dò mô hình đặc trưng trên vòng trong
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=k))
    st.optimize(lambda t: tune.feat_cv(tune.suggest_feat(t), recs, inner, labels), n_trials=FEAT_TRIALS)
    feat_p = tune.suggest_feat(optuna.trial.FixedTrial(st.best_params))
    _, feat_oof = tune.feat_cv(feat_p, recs, inner, labels, return_oof=True)
    print(f"  [fold {k}] đặc trưng: AUC trong {st.best_value:.4f} {feat_p} ({time.time() - t0:.0f}s)", flush=True)

    # 2) OOF mạng nơ-ron (cấu hình cố định, NN_SEEDS seed)
    oofs = [tune.nn_cv(nn_p, recs, inner, labels, return_oof=True, seed_base=100 + 1000 * sd)[1]
            for sd in range(NN_SEEDS)]
    nn_oof = {s: float(np.mean([o[s] for o in oofs])) for s in oofs[0]}
    subs = sorted(nn_oof)
    y = np.array([labels[s] for s in subs])
    fold_of = {s: i for i, f in enumerate(inner) for s in f}
    dec = tune.choose_decision(y, np.array([nn_oof[s] for s in subs]), np.array([feat_oof[s] for s in subs]),
                               np.array([fold_of[s] for s in subs]))
    print(f"  [fold {k}] ghép: w={dec['w']:.2f} thr={dec['thr']:.3f} ±{dec['delta']:.2f} "
          f"(AUC trong {dec['fold_mean_auc']:.4f}) ({time.time() - t0:.0f}s)", flush=True)

    # 3) huấn luyện lại trên 4/5, dự đoán 1/5 còn lại
    F = tune.features(feat_p["cutoff"], feat_p.get("thr", 0.2), feat_p.get("fset", "base"))
    tr_recs = [r for r in recs if r.subject in set(train_subs)]
    fm = build_feature_model(feat_p["kind"], **{a: b for a, b in feat_p.items() if a not in tune.FEAT_KEYS})
    fm.fit(np.stack([F[r.file] for r in tr_recs]), np.array([r.label for r in tr_recs]))
    sig = tune.signals(nn_p["cutoff"], nn_p["norm"])
    models = [tune.train_nn(nn_p, recs, train_subs, sig, seed=7 + sd, labels=labels)[0] for sd in range(NN_SEEDS)]
    nn_te, _, _ = tune.score_subjects(tune._AvgModel(models), recs, test_subs, sig, int(nn_p["win_sec"] * tune.FS))
    te_recs = [r for r in recs if r.subject in test_subs and r.walk == tune.SCORE_WALK]
    f_te = dict(zip([r.subject for r in te_recs], fm.predict_proba(np.stack([F[r.file] for r in te_recs]))[:, 1]))
    preds = {s: {"label": int(labels[s]), "p_nn": float(nn_te[s]), "p_feat": float(f_te[s]),
                 "p": float(dec["w"] * nn_te[s] + (1 - dec["w"]) * f_te[s])} for s in sorted(nn_te)}
    import tensorflow as tf
    tf.keras.backend.clear_session()
    return {"fold": k, "feature_params": feat_p, "inner_feat_auc": st.best_value, "w": dec["w"], "thr": dec["thr"],
            "delta": dec["delta"], "inner_fold_mean_auc": dec["fold_mean_auc"], "predictions": preds,
            "decision_rule": tune.DECISION_RULE,
            "inner_oof": {s: {"label": int(labels[s]), "fold": int(fold_of[s]), "p_nn": float(nn_oof[s]),
                              "p_feat": float(feat_oof[s])} for s in subs},
            "minutes": (time.time() - t0) / 60}


def redecide(f, speeds):
    """Tính lại trọng số, ngưỡng, vùng (chỉ lót giày) và bộ kết hợp tốc độ từ OOF vòng trong đã lưu."""
    io = f["inner_oof"]
    subs = sorted(io)
    y = np.array([io[s]["label"] for s in subs])
    pn = np.array([io[s]["p_nn"] for s in subs]); pf = np.array([io[s]["p_feat"] for s in subs])
    dec = tune.choose_decision(y, pn, pf, np.array([io[s]["fold"] for s in subs]))
    sp_params, _ = tune.fit_speed_combiner(y, dec["pe"], [speeds.get(s) for s in subs])
    pr = f["predictions"]
    for s, v in pr.items():
        v["p"] = float(dec["w"] * v["p_nn"] + (1 - dec["w"]) * v["p_feat"])
    ps = tune.apply_speed_combiner(sp_params, [pr[s]["p"] for s in pr], [speeds.get(s) for s in pr])
    for s, q in zip(pr, ps):
        pr[s]["p_speed"] = float(q)
    return f | {"w": dec["w"], "thr": dec["thr"], "delta": dec["delta"], "inner_fold_mean_auc": dec["fold_mean_auc"],
                "decision_rule": tune.DECISION_RULE, "speed_model": sp_params}


def speed_summary(folds):
    rows = [(v, f) for f in folds for v in f["predictions"].values()]
    y = np.array([v["label"] for v, _ in rows]); q = np.array([v["p_speed"] for v, _ in rows])
    dl = np.array([f["speed_model"]["uncertain_delta"] for _, f in rows])
    pred = (q >= 0.5).astype(int); conf = np.abs(q - 0.5) >= dl
    yc, pc_ = y[conf], pred[conf]
    return {"auc_pooled": float(roc_auc_score(y, q)), "accuracy": float((pred == y).mean()),
            "band": {"coverage": float(conf.mean()), "n_uncertain": int((~conf).sum()),
                     "accuracy_confident": float((pc_ == yc).mean()),
                     "n_pd_confident_correct": int(((pc_ == 1) & (yc == 1)).sum()),
                     "n_normal_confident_correct": int(((pc_ == 0) & (yc == 0)).sum()),
                     "sensitivity_confident": float(((pc_ == 1) & (yc == 1)).sum() / max((yc == 1).sum(), 1)),
                     "specificity_confident": float(((pc_ == 0) & (yc == 0)).sum() / max((yc == 0).sum(), 1))},
            "deltas": [f["speed_model"]["uncertain_delta"] for f in folds]}


def summarize(folds):
    rows = [(s, v, f) for f in folds for s, v in f["predictions"].items()]
    y = np.array([v["label"] for _, v, _ in rows])
    p = np.array([v["p"] for _, v, _ in rows])
    thr = np.array([f["thr"] for _, _, f in rows]); dl = np.array([f["delta"] for _, _, f in rows])
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    sens = tp / max((y == 1).sum(), 1); spec = tn / max((y == 0).sum(), 1)
    conf = np.abs(p - thr) >= dl
    yc, pc_ = y[conf], pred[conf]
    fold_aucs = [roc_auc_score([v["label"] for v in f["predictions"].values()], [v["p"] for v in f["predictions"].values()])
                 for f in folds]
    rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            boot.append(roc_auc_score(y[i], p[i]))
    res = {
        "n_subjects": int(len(y)), "auc_pooled": float(roc_auc_score(y, p)), "auc_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "auc_fold_mean": float(np.mean(fold_aucs)), "auc_fold_std": float(np.std(fold_aucs)), "auc_folds": fold_aucs,
        "accuracy": float((pred == y).mean()), "sensitivity": float(sens), "specificity": float(spec),
        "balanced_accuracy": float((sens + spec) / 2),
        "auc_nn_only": float(roc_auc_score(y, [v["p_nn"] for _, v, _ in rows])),
        "auc_features_only": float(roc_auc_score(y, [v["p_feat"] for _, v, _ in rows])),
        "band": {"coverage": float(conf.mean()), "n_uncertain": int((~conf).sum()),
                 "accuracy_confident": float((pc_ == yc).mean()) if conf.any() else None,
                 "sensitivity_confident": float(((pc_ == 1) & (yc == 1)).sum() / max((yc == 1).sum(), 1)),
                 "specificity_confident": float(((pc_ == 0) & (yc == 0)).sum() / max((yc == 0).sum(), 1))},
        "per_fold": [{a: f[a] for a in ("fold", "w", "thr", "delta", "inner_feat_auc", "inner_fold_mean_auc", "minutes")} for f in folds],
    }
    return res


def resummarize():
    from gait_data import load_speeds
    speeds = load_speeds()
    folds = []
    for k in range(OUTER_K):
        fp = OUT / f"fold_{k}.json"
        f = redecide(json.loads(fp.read_text(encoding="utf-8")), speeds)
        fp.write_text(json.dumps(f, indent=2), encoding="utf-8")
        folds.append(f)
    res = summarize(folds) | {"speed": speed_summary(folds)}
    (OUT / "nested_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({a: res[a] for a in res if a != "per_fold"}, indent=2))


def main():
    if "--resummarize" in sys.argv:
        return resummarize()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    recs = load_recordings()
    labels = {r.subject: r.label for r in recs}
    all_subs = list(subject_table(recs)["subject"])
    outer = group_folds(all_subs, recs, OUTER_K, OUTER_SEED)
    nn_p, nn_study, nn_val = tune.best_nn_params(f"sqlite:///{tune.OUT / 'tuning.db'}")
    print(f"[nested] {len(all_subs)} người, {OUTER_K} fold ngoài; NN cố định từ '{nn_study}' (CV {nn_val:.4f})", flush=True)
    folds = []
    for k in range(OUTER_K):
        fp = OUT / f"fold_{k}.json"
        if fp.exists():
            f = json.loads(fp.read_text(encoding="utf-8"))
            if f.get("nn_params") == nn_p and f.get("decision_rule") == tune.DECISION_RULE:
                print(f"[nested] fold {k}: đã có, bỏ qua", flush=True)
                folds.append(f)
                continue
        print(f"[nested] fold {k} ...", flush=True)
        f = run_fold(k, recs, outer, labels, nn_p) | {"nn_params": nn_p, "nn_study": nn_study}
        fp.write_text(json.dumps(f, indent=2), encoding="utf-8")
        folds.append(f)
        print(f"[nested] fold {k} xong: AUC {roc_auc_score([v['label'] for v in f['predictions'].values()], [v['p'] for v in f['predictions'].values()]):.4f} ({f['minutes']:.0f} phút)", flush=True)
    res = summarize(folds)
    (OUT / "nested_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT / "nested.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps({a: res[a] for a in res if a != "per_fold"}, indent=2))


if __name__ == "__main__":
    main()
