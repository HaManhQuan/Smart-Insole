"""
tune.py — Dò siêu tham số pipeline v2 (chia theo người, có tập TEST giữ riêng)
==============================================================================
Quy trình chống "ăn gian":
  1. holdout_split(): 20% số người → TEST cuối, KHÔNG dùng trong lúc dò.
  2. 80% còn lại (DEV) chia 5 fold theo người; mỗi cấu hình được chấm bằng AUC mức
     người trung bình qua 5 fold (chỉ dùng bản ghi "_01" — đi bộ bình thường — để chấm).
  3. Chọn cấu hình tốt nhất, ghép mô hình NN + mô hình đặc trưng, chọn trọng số ghép và
     ngưỡng quyết định trên dự đoán out-of-fold của DEV.
  4. Huấn luyện lại trên toàn bộ DEV, đánh giá ĐÚNG MỘT LẦN trên TEST.

Chạy từ thư mục gốc project:
    python ml/src/tune.py features --trials 300
    python ml/src/tune.py nn --trials 60 --timeout-min 240
    python ml/src/tune.py final
Kết quả: ml/experiments/tuning/ (sqlite optuna, best_*.json, final_report.json, mô hình).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score, roc_curve

from gait_data import (EXT_FEATURE_NAMES, FS, FEATURE_NAMES, gait_features, gait_features_ext, group_folds,
                       holdout_split, load_recordings, prepare_signal, windows)
from gait_models import build_feature_model, build_nn

OUT = Path("ml/experiments/tuning")
K = 5
FOLD_SEED = 0
SCORE_WALK = 1          # chỉ chấm điểm trên bản ghi đi bộ bình thường


# ---------------------------------------------------------------------------
# Cache tín hiệu đã tiền xử lý
# ---------------------------------------------------------------------------

_SIG = {}


def signals(cutoff: float, norm: str):
    key = (cutoff, norm)
    if key not in _SIG:
        _SIG[key] = {r.file: (prepare_signal(r.right, 100, cutoff, norm), prepare_signal(r.left, 100, cutoff, norm))
                     for r in load_recordings()}
    return _SIG[key]


def setup():
    recs = load_recordings()
    dev, test = holdout_split(recs)
    folds = group_folds(dev, recs, K, FOLD_SEED)
    labels = {r.subject: r.label for r in recs}
    return recs, dev, test, folds, labels


def subject_auc(probs: dict, labels: dict) -> float:
    s = sorted(probs)
    return float(roc_auc_score([labels[k] for k in s], [probs[k] for k in s]))


# ---------------------------------------------------------------------------
# Mô hình đặc trưng
# ---------------------------------------------------------------------------

_FEAT = {}


FEAT_KEYS = ("cutoff", "kind", "thr", "fset")      # tham số trích đặc trưng (không truyền vào bộ phân loại)


def features(cutoff: float, thr: float = 0.2, fset: str = "base"):
    key = (cutoff, thr, fset)
    if key not in _FEAT:
        sig = signals(cutoff, "p99")
        fn = gait_features if fset == "base" else gait_features_ext
        _FEAT[key] = {f: fn(sig[f][0], thr_frac=thr) for f in sig}
    return _FEAT[key]


def feat_cv(params: dict, recs, folds, labels, return_oof=False):
    F = features(params["cutoff"], params.get("thr", 0.2), params.get("fset", "base"))
    mp = {k: v for k, v in params.items() if k not in FEAT_KEYS}
    oof, aucs = {}, []
    for k in range(K):
        test_subs = set(folds[k])
        tr = [r for r in recs if r.subject not in test_subs and any(r.subject in f for f in folds)]
        te = [r for r in recs if r.subject in test_subs and r.walk == SCORE_WALK]
        X = np.stack([F[r.file] for r in tr]); y = np.array([r.label for r in tr])
        m = build_feature_model(params["kind"], **mp).fit(X, y)
        p = m.predict_proba(np.stack([F[r.file] for r in te]))[:, 1]
        fold = {r.subject: float(pi) for r, pi in zip(te, p)}
        aucs.append(subject_auc(fold, labels)); oof.update(fold)
    return (float(np.mean(aucs)), oof) if return_oof else float(np.mean(aucs))


def suggest_feat(t: optuna.Trial) -> dict:
    p = {"cutoff": t.suggest_categorical("cutoff", [5.0, 8.0, 10.0, 15.0, 20.0]),
         "kind": t.suggest_categorical("kind", ["logreg", "svm", "rf", "hgb"])}
    if p["kind"] in ("logreg", "svm"):
        p["C"] = t.suggest_float(p["kind"] + "_C", 1e-3, 1e2, log=True)
    if p["kind"] == "svm":
        p["gamma"] = t.suggest_float("gamma", 1e-3, 1.0, log=True)
    if p["kind"] == "rf":
        p["n_estimators"] = t.suggest_int("n_estimators", 100, 800, step=100)
        p["max_depth"] = t.suggest_categorical("rf_max_depth", [None, 3, 5, 8, 12])
        p["min_samples_leaf"] = t.suggest_int("rf_min_samples_leaf", 1, 10)
        p["max_features"] = t.suggest_categorical("max_features", ["sqrt", "log2", 0.5])
    if p["kind"] == "hgb":
        p["learning_rate"] = t.suggest_float("learning_rate", 0.01, 0.3, log=True)
        p["max_depth"] = t.suggest_categorical("hgb_max_depth", [None, 2, 3, 5])
        p["max_leaf_nodes"] = t.suggest_int("max_leaf_nodes", 4, 31)
        p["l2"] = t.suggest_float("l2", 1e-4, 10, log=True)
        p["min_samples_leaf"] = t.suggest_int("hgb_min_samples_leaf", 5, 40)
    return p


def suggest_feat2(t: optuna.Trial) -> dict:
    """Lượt dò 2: thêm tần số cắt thấp, ngưỡng phát hiện chạm đất, bộ đặc trưng mở rộng."""
    p = {"cutoff": t.suggest_categorical("cutoff", [2.0, 3.0, 4.0, 5.0, 8.0]),
         "thr": t.suggest_categorical("thr", [0.1, 0.15, 0.2, 0.25, 0.3]),
         "fset": t.suggest_categorical("fset", ["base", "ext"]),
         "kind": t.suggest_categorical("kind", ["rf", "hgb"])}
    if p["kind"] == "rf":
        p["n_estimators"] = t.suggest_int("n_estimators", 200, 1000, step=100)
        p["max_depth"] = t.suggest_categorical("rf_max_depth", [None, 3, 4, 5, 6, 8])
        p["min_samples_leaf"] = t.suggest_int("rf_min_samples_leaf", 1, 12)
        p["max_features"] = t.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, 0.7])
    else:
        p["learning_rate"] = t.suggest_float("learning_rate", 0.01, 0.2, log=True)
        p["max_depth"] = t.suggest_categorical("hgb_max_depth", [None, 2, 3, 4])
        p["max_leaf_nodes"] = t.suggest_int("max_leaf_nodes", 4, 31)
        p["l2"] = t.suggest_float("l2", 1e-3, 10, log=True)
        p["min_samples_leaf"] = t.suggest_int("hgb_min_samples_leaf", 5, 40)
    return p


def feat_cv_rep(params, recs, dev, labels, seeds=(0, 1, 2)):
    """AUC mức người trung bình qua 5-fold lặp với nhiều cách chia (ổn định hơn 1 lần chia)."""
    return float(np.mean([feat_cv(params, recs, group_folds(dev, recs, K, sd), labels) for sd in seeds]))


def cmd_features2(args):
    recs, dev, test, folds, labels = setup()
    study = optuna.create_study(direction="maximize", study_name="features2",
                                storage=f"sqlite:///{OUT / 'tuning.db'}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=3, n_startup_trials=25))

    def cb(st, tr):
        if tr.number % 10 == 0:
            print(f"[features2] trial {tr.number} value={tr.value:.4f} best={st.best_value:.4f}", flush=True)

    study.optimize(lambda t: feat_cv_rep(suggest_feat2(t), recs, dev, labels), n_trials=args.trials,
                   callbacks=[cb], show_progress_bar=False)
    best = suggest_feat2(optuna.trial.FixedTrial(study.best_params))
    auc, oof = feat_cv(best, recs, folds, labels, return_oof=True)
    (OUT / "best_features2.json").write_text(json.dumps(
        {"params": best, "cv_subject_auc": auc, "cv_rep_auc": study.best_value, "oof": oof}, indent=2))
    print(f"[features2] best repeated-CV AUC = {study.best_value:.4f} (fold-seed 0: {auc:.4f}) params = {best}")


def cmd_features(args):
    recs, dev, test, folds, labels = setup()
    study = optuna.create_study(direction="maximize", study_name="features",
                                storage=f"sqlite:///{OUT / 'tuning.db'}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1))
    study.optimize(lambda t: feat_cv(suggest_feat(t), recs, folds, labels), n_trials=args.trials,
                   show_progress_bar=False)
    best = suggest_feat(optuna.trial.FixedTrial(study.best_params))
    auc, oof = feat_cv(best, recs, folds, labels, return_oof=True)
    (OUT / "best_features.json").write_text(json.dumps({"params": best, "cv_subject_auc": auc, "oof": oof}, indent=2))
    print(f"[features] best CV subject AUC = {auc:.4f}  params = {best}")


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

def make_xy(recs, subjects: set, sig, win, stride, use_left):
    X, y = [], []
    for r in recs:
        if r.subject not in subjects:
            continue
        right, left = sig[r.file]
        for s in ([right, left] if use_left else [right]):
            w = windows(s, win, stride)
            X.append(w); y.append(np.full(len(w), r.label, np.float32))
    return np.concatenate(X), np.concatenate(y)


def score_subjects(model, recs, subjects: set, sig, win, batch=512):
    """Xác suất mức người = trung bình xác suất các cửa sổ (bước 1 s) của bản ghi _01."""
    out, win_p, win_y = {}, [], []
    for r in recs:
        if r.subject in subjects and r.walk == SCORE_WALK:
            w = windows(sig[r.file][0], win, FS)
            p = model.predict(w, batch_size=batch, verbose=0).ravel()
            out[r.subject] = float(p.mean()); win_p.append(p); win_y.append(np.full(len(p), r.label))
    return out, np.concatenate(win_p), np.concatenate(win_y)


def train_nn(p: dict, recs, train_subs: list, sig, seed: int, labels, max_epochs=None):
    import tensorflow as tf
    max_epochs = max_epochs or p.get("max_epochs", 60)
    tf.keras.utils.set_random_seed(seed)
    win = int(p["win_sec"] * FS); stride = max(int(win * p["stride_frac"]), FS // 2)
    # validation nội bộ: ~15% người của tập train (phân tầng theo nhãn) → early stopping
    rng = np.random.default_rng(seed)
    val_subs = set()
    for lab in (0, 1):
        s = np.array(sorted(x for x in train_subs if labels[x] == lab)); rng.shuffle(s)
        val_subs |= set(s[: max(2, int(0.15 * len(s)))])
    fit_subs = set(train_subs) - val_subs
    Xtr, ytr = make_xy(recs, fit_subs, sig, win, stride, p["use_left"])
    Xva, yva = make_xy(recs, val_subs, sig, win, win // 2, False)
    cw = {c: len(ytr) / (2 * max((ytr == c).sum(), 1)) for c in (0, 1)}
    model = build_nn(win, 4, arch=p["arch"], filters=p["filters"], kernel=p["kernel"], blocks=p["blocks"],
                     rnn_units=p["rnn_units"], dense=p["dense"], dropout=p["dropout"], l2=p["l2"], lr=p["lr"],
                     aug_scale=p["aug_scale"], aug_gamma=p["aug_gamma"], aug_noise=p["aug_noise"])
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=p["patience"], restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=max(2, p["patience"] // 2), min_lr=1e-5)]
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=max_epochs, batch_size=p["batch"],
                  class_weight=cw, callbacks=cbs, verbose=0, shuffle=True)
    return model, len(h.history["loss"])


def suggest_nn(t: optuna.Trial) -> dict:
    p = {
        "win_sec": t.suggest_categorical("win_sec", [2.5, 5.0, 7.5, 10.0]),
        "stride_frac": t.suggest_categorical("stride_frac", [0.25, 0.5]),
        "cutoff": t.suggest_categorical("cutoff", [8.0, 12.0, 20.0]),
        "norm": t.suggest_categorical("norm", ["p99", "minmax", "zscore"]),
        "use_left": t.suggest_categorical("use_left", [True, False]),
        "arch": t.suggest_categorical("arch", ["cnn_gru", "cnn_gap", "bilstm"]),
        "filters": t.suggest_categorical("filters", [16, 32, 64]),
        "kernel": t.suggest_categorical("kernel", [3, 5, 7, 9]),
        "blocks": t.suggest_int("blocks", 2, 4),
        "rnn_units": t.suggest_categorical("rnn_units", [16, 32, 64]),
        "dense": t.suggest_categorical("dense", [16, 32, 64]),
        "dropout": t.suggest_float("dropout", 0.1, 0.5),
        "l2": t.suggest_float("l2", 1e-6, 1e-3, log=True),
        "lr": t.suggest_float("lr", 3e-4, 3e-3, log=True),
        "batch": t.suggest_categorical("batch", [32, 64, 128]),
        "aug_scale": t.suggest_categorical("aug_scale", [0.0, 0.1, 0.2]),
        "aug_gamma": t.suggest_categorical("aug_gamma", [0.0, 0.2, 0.4]),
        "aug_noise": t.suggest_categorical("aug_noise", [0.0, 0.02]),
        "patience": t.suggest_categorical("patience", [6, 10]),
    }
    if p["arch"] == "bilstm" and p["win_sec"] > 5.0:     # BiLSTM trên chuỗi dài quá chậm trên CPU
        p["win_sec"] = 5.0
    return p


def suggest_nn_wide(t: optuna.Trial) -> dict:
    """Vùng dò mở rộng: lượt dò đầu cho thấy nhiều tham số tốt nhất nằm ở biên
    (cửa sổ 10 s, kernel 9, 4 khối, batch 32, 16 bộ lọc, lr gần 3e-4, dropout gần 0,5)."""
    return {
        "win_sec": t.suggest_categorical("win_sec", [7.5, 10.0, 12.5, 15.0, 20.0]),
        "stride_frac": t.suggest_categorical("stride_frac", [0.25, 0.5]),
        "cutoff": t.suggest_categorical("cutoff", [8.0, 12.0, 20.0]),
        "norm": t.suggest_categorical("norm", ["p99", "minmax"]),
        "use_left": t.suggest_categorical("use_left", [True, False]),
        "arch": t.suggest_categorical("arch", ["cnn_gru", "cnn_gap"]),
        "filters": t.suggest_categorical("filters", [8, 16, 32]),
        "kernel": t.suggest_categorical("kernel", [7, 9, 11, 13, 15]),
        "blocks": t.suggest_int("blocks", 3, 6),
        "rnn_units": t.suggest_categorical("rnn_units", [16, 32, 64]),
        "dense": t.suggest_categorical("dense", [16, 32, 64]),
        "dropout": t.suggest_float("dropout", 0.3, 0.65),
        "l2": t.suggest_float("l2", 1e-6, 1e-3, log=True),
        "lr": t.suggest_float("lr", 1e-4, 1e-3, log=True),
        "batch": t.suggest_categorical("batch", [16, 32, 64]),
        "aug_scale": t.suggest_categorical("aug_scale", [0.0, 0.1, 0.2, 0.3]),
        "aug_gamma": t.suggest_categorical("aug_gamma", [0.0, 0.2, 0.4]),
        "aug_noise": t.suggest_categorical("aug_noise", [0.0, 0.02]),
        "patience": t.suggest_categorical("patience", [10, 15]),
        "max_epochs": 80,
    }


SUGGEST = {"nn": suggest_nn, "nn_wide": suggest_nn_wide}


def best_nn_params(storage: str) -> tuple[dict, str, float]:
    """Cấu hình NN có AUC kiểm định chéo cao nhất trong các study đã chạy."""
    best = None
    for name, fn in SUGGEST.items():
        try:
            st = optuna.load_study(study_name=name, storage=storage)
            v = st.best_value
        except Exception:  # noqa: BLE001  (study chưa có / chưa có trial nào xong)
            continue
        if best is None or v > best[2]:
            best = (fn(optuna.trial.FixedTrial(st.best_params)), name, v)
    return best


def nn_cv(p, recs, folds, labels, trial=None, return_oof=False, seed_base=100):
    sig = signals(p["cutoff"], p["norm"])
    oof, aucs, epochs = {}, [], []
    for k in range(K):
        train_subs = [s for i, f in enumerate(folds) if i != k for s in f]
        model, ep = train_nn(p, recs, train_subs, sig, seed=seed_base + k, labels=labels)
        fold, _, _ = score_subjects(model, recs, set(folds[k]), sig, int(p["win_sec"] * FS))
        aucs.append(subject_auc(fold, labels)); oof.update(fold); epochs.append(ep)
        import tensorflow as tf
        tf.keras.backend.clear_session()
        if trial is not None:
            trial.report(float(np.mean(aucs)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    if trial is not None:
        trial.set_user_attr("fold_aucs", aucs); trial.set_user_attr("epochs", epochs)
    return (float(np.mean(aucs)), oof) if return_oof else float(np.mean(aucs))


def cmd_nn(args):
    recs, dev, test, folds, labels = setup()
    storage = f"sqlite:///{OUT / 'tuning.db'}"
    suggest = SUGGEST[args.study]
    fresh = args.study not in optuna.get_all_study_names(storage)
    study = optuna.create_study(direction="maximize", study_name=args.study, storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=None if args.study != "nn" else 2,
                                                                   n_startup_trials=12),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    if fresh and args.study == "nn_wide":
        # điểm xuất phát: cấu hình tốt nhất của lượt dò trước (nằm trong vùng mới)
        old = optuna.load_study(study_name="nn", storage=storage).best_params
        study.enqueue_trial({k: v for k, v in old.items() if k not in ("arch",)} | {"arch": old["arch"]})

    def cb(st, tr):
        print(f"[nn] trial {tr.number} {tr.state.name} value={tr.value} best={st.best_value:.4f} "
              f"params={tr.params}", flush=True)

    def objective(t):
        p = suggest(t)
        if args.skip_bilstm and p["arch"] == "bilstm":
            # BiLSTM: 25–85 phút/cấu hình trên CPU, chưa lần nào tốt hơn CNN → bỏ qua
            raise optuna.TrialPruned("bilstm skipped")
        return nn_cv(p, recs, folds, labels, trial=t)

    # đánh dấu FAIL các trial bị bỏ dở do tiến trình trước bị dừng
    for tr in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study._storage.set_trial_state_values(tr._trial_id, optuna.trial.TrialState.FAIL)
    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    remaining = max(0, args.total_trials - done) if args.total_trials else args.trials
    print(f"[nn] study={args.study}: đã xong {done} trial, chạy thêm tối đa {remaining}", flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=args.timeout_min * 60, callbacks=[cb])
    print(f"[nn] best CV subject AUC = {study.best_value:.4f} params = {study.best_params}")


# ---------------------------------------------------------------------------
# Final: ghép mô hình, chọn ngưỡng trên OOF, huấn luyện lại trên DEV, đánh giá TEST
# ---------------------------------------------------------------------------

class _AvgModel:
    """Trung bình xác suất của nhiều mạng (khác seed) — giảm phương sai."""

    def __init__(self, models):
        self.models = models

    def predict(self, x, batch_size=512, verbose=0):
        return np.mean([m.predict(x, batch_size=batch_size, verbose=verbose) for m in self.models], axis=0)


def metrics_at(y, p, thr):
    y = np.asarray(y); pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return {"auc": float(roc_auc_score(y, p)), "accuracy": (tp + tn) / len(y), "sensitivity": sens,
            "specificity": spec, "balanced_accuracy": (sens + spec) / 2, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n": int(len(y))}


# Chỉ lót giày: vùng nhỏ nhất cho accuracy ≥ 90 % ngoài vùng, nhưng vẫn kết luận ≥ 50 % số người
# (ép 90 % không kèm điều kiện này → vùng ±0,37, gần như không bao giờ kết luận "Parkinson").
UNCERTAIN_TARGET_ACC = 0.90
UNCERTAIN_MIN_COVERAGE = 0.5
UNCERTAIN_MAX_DELTA = 0.30
DECISION_RULE = "acc90_cov50"   # ghi vào fold nested để biết quy tắc đã dùng

# Lót giày + tốc độ đi (bài đi 10 mét): hồi quy logistic trên [logit P(mô hình), tốc độ m/s];
# vùng quanh 0,5 nhỏ nhất cho accuracy ≥ 90 % (OOF), vẫn kết luận ≥ SPEED_MIN_CONFIDENT người.
SPEED_TARGET_ACC = 0.90
SPEED_MIN_CONFIDENT = 20
SPEED_MAX_DELTA = 0.49


def band_metrics(y, p, thr, delta):
    y = np.asarray(y); p = np.asarray(p)
    conf = np.abs(p - thr) >= delta
    out = {"delta": float(delta), "coverage": float(conf.mean()), "n_uncertain": int((~conf).sum())}
    if conf.sum() and len(set(y[conf])) == 2:
        m = metrics_at(y[conf], p[conf], thr)
        out |= {k: m[k] for k in ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "n")}
    return out


def choose_decision(y, pn, pf, fk):
    """Trên OOF: trọng số ghép (AUC trung bình theo fold), ngưỡng Youden, độ rộng vùng chưa chắc chắn."""
    y = np.asarray(y)

    def fold_mean_auc(p):
        return float(np.mean([roc_auc_score(y[fk == k], p[fk == k]) for k in np.unique(fk)]))

    best_w, best_auc = 1.0, -1
    for w in np.linspace(0, 1, 21):
        a = fold_mean_auc(w * pn + (1 - w) * pf)
        if a > best_auc + 1e-9:
            best_w, best_auc = float(w), float(a)
    pe = best_w * pn + (1 - best_w) * pf
    fpr, tpr, thr = roc_curve(y, pe)
    best_thr = float(thr[np.argmax(tpr - fpr)])
    delta, fallback = None, (0.0, -1.0)
    for d in np.arange(0.0, UNCERTAIN_MAX_DELTA + 1e-9, 0.01):
        b = band_metrics(y, pe, best_thr, d)
        if b["coverage"] < UNCERTAIN_MIN_COVERAGE or "accuracy" not in b:
            break
        if b["accuracy"] > fallback[1]:
            fallback = (float(d), b["accuracy"])
        if b["accuracy"] >= UNCERTAIN_TARGET_ACC:
            delta = float(d)
            break
    if delta is None:
        delta = fallback[0]
    return {"w": best_w, "thr": best_thr, "delta": delta, "fold_mean_auc": best_auc,
            "nn_fold_mean_auc": fold_mean_auc(pn), "feat_fold_mean_auc": fold_mean_auc(pf), "pe": pe}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def speed_matrix(p_ens, speeds, fill):
    """[logit P(mô hình), tốc độ m/s]; thiếu tốc độ → điền trung vị của tập huấn luyện."""
    sp = np.array([fill if v is None or not np.isfinite(v) else v for v in speeds], dtype=float)
    return np.c_[_logit(p_ens), sp]


def fit_speed_combiner(y, p_ens, speeds):
    """Học bộ kết hợp lót giày + tốc độ trên OOF; chọn vùng bằng dự đoán chéo (không dùng lại chính nó).
    Trả về dict lưu được vào config.json + xác suất OOF của bộ kết hợp."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = np.asarray(y)
    fill = float(np.nanmedian([v for v in speeds if v is not None]))
    X = speed_matrix(p_ens, speeds, fill)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    q = cross_val_predict(model, X, y, cv=StratifiedKFold(K, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    delta, fallback = None, (0.0, -1.0)
    for d in np.arange(0.0, SPEED_MAX_DELTA + 1e-9, 0.01):
        conf = np.abs(q - 0.5) >= d
        if conf.sum() < SPEED_MIN_CONFIDENT:
            break
        acc = float(((q[conf] >= 0.5) == y[conf]).mean())
        if acc > fallback[1]:
            fallback = (float(d), acc)
        if acc >= SPEED_TARGET_ACC:
            delta = float(d)
            break
    if delta is None:
        delta = fallback[0]
    model.fit(X, y)
    sc, lr = model[0], model[1]
    params = {"features": ["logit_p_insole", "speed_mps"], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
              "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": 0.5,
              "uncertain_delta": delta, "speed_fill": fill}
    return params, q


def apply_speed_combiner(params, p_ens, speeds):
    X = speed_matrix(p_ens, speeds, params["speed_fill"])
    z = ((X - np.array(params["mean"])) / np.array(params["scale"])) @ np.array(params["coef"]) + params["intercept"]
    return 1 / (1 + np.exp(-z))


def cmd_speed(args):
    """Thêm bộ kết hợp lót giày + tốc độ đi vào mô hình đã có (không huấn luyện lại mạng).
    Cần final_report.json có dev_oof_predictions (lệnh final ghi ra)."""
    from gait_data import load_speeds
    rep = json.loads((OUT / "final_report.json").read_text())
    if "dev_oof_predictions" not in rep:
        raise SystemExit("final_report.json chưa có dev_oof_predictions → chạy lại: python ml/src/tune.py final")
    speeds = load_speeds()
    dev = rep["dev_oof_predictions"]
    subs = sorted(dev)
    y = np.array([dev[s]["label"] for s in subs])
    params, q = fit_speed_combiner(y, [dev[s]["p"] for s in subs], [speeds.get(s) for s in subs])
    conf = np.abs(q - 0.5) >= params["uncertain_delta"]
    dev_band = {"delta": params["uncertain_delta"], "coverage": float(conf.mean()), "n_uncertain": int((~conf).sum()),
                "accuracy": float(((q[conf] >= 0.5) == y[conf]).mean()), "auc": float(roc_auc_score(y, q))}
    tp = rep["test_predictions"]
    ts = sorted(tp)
    yt = np.array([tp[s]["label"] for s in ts])
    qt = apply_speed_combiner(params, [tp[s]["p"] for s in ts], [speeds.get(s) for s in ts])
    rep["speed_model"] = params
    rep["speed_dev_oof_band"] = dev_band
    rep["speed_test_subject"] = metrics_at(yt, qt, 0.5)
    rep["speed_test_band"] = band_metrics(yt, qt, 0.5, params["uncertain_delta"])
    rep["speed_test_predictions"] = {s: {"label": int(tp[s]["label"]), "p": float(v), "speed": speeds.get(s)}
                                     for s, v in zip(ts, qt)}
    (OUT / "final_report.json").write_text(json.dumps(rep, indent=2))
    cfg_path = Path("ml/models/v2/config.json")
    cfg = json.loads(cfg_path.read_text())
    cfg["speed_model"] = params
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: rep[k] for k in ("speed_model", "speed_dev_oof_band", "speed_test_subject", "speed_test_band")},
                     indent=2))


def cmd_final(args):
    import joblib
    import tensorflow as tf
    recs, dev, test, folds, labels = setup()
    storage = f"sqlite:///{OUT / 'tuning.db'}"
    nn_best, nn_study, nn_best_val = best_nn_params(storage)
    print(f"[final] NN tốt nhất từ study '{nn_study}' (AUC CV {nn_best_val:.4f}): {nn_best}", flush=True)
    fpath = OUT / "best_features2.json"
    if not fpath.exists():
        fpath = OUT / "best_features.json"
    fbest = json.loads(fpath.read_text())
    feat_p, feat_oof = fbest["params"], fbest["oof"]
    n_seeds = args.nn_seeds

    print(f"[final] OOF của NN tốt nhất (5 fold × {n_seeds} seed)...", flush=True)
    oofs, nn_aucs = [], []
    for sd in range(n_seeds):
        a_, o_ = nn_cv(nn_best, recs, folds, labels, return_oof=True, seed_base=100 + 1000 * sd)
        oofs.append(o_); nn_aucs.append(a_)
    nn_auc = float(np.mean(nn_aucs))
    nn_oof = {s_: float(np.mean([o[s_] for o in oofs])) for s_ in oofs[0]}
    subs = sorted(nn_oof)
    y = np.array([labels[s] for s in subs])
    pn = np.array([nn_oof[s] for s in subs]); pf = np.array([feat_oof[s] for s in subs])
    fold_of = {s_: k for k, f in enumerate(folds) for s_ in f}
    fk = np.array([fold_of[s_] for s_ in subs])

    # trọng số ghép (AUC trung bình theo fold — AUC gộp bất lợi cho mô hình có thang xác suất lệch giữa
    # các fold), ngưỡng Youden, vùng "chưa chắc chắn" — tất cả chọn trên OOF của DEV
    dec = choose_decision(y, pn, pf, fk)
    best_w, best_thr, best_delta, pe = dec["w"], dec["thr"], dec["delta"], dec["pe"]
    oof_metrics = metrics_at(y, pe, best_thr)
    oof_band = band_metrics(y, pe, best_thr, best_delta)
    print(f"[final] OOF (AUC trung bình fold): NN={dec['nn_fold_mean_auc']:.4f} Feat={dec['feat_fold_mean_auc']:.4f} "
          f"Ensemble(w={best_w:.2f})={dec['fold_mean_auc']:.4f} thr={best_thr:.3f} "
          f"vùng chưa chắc ±{best_delta:.2f} → {oof_band}", flush=True)

    # Huấn luyện lại trên toàn bộ DEV
    sig = signals(nn_best["cutoff"], nn_best["norm"])
    nn_models, eps = [], []
    for sd in range(n_seeds):
        m_, e_ = train_nn(nn_best, recs, dev, sig, seed=7 + sd, labels=labels)
        nn_models.append(m_); eps.append(e_)
    ep = eps
    nn_model = _AvgModel(nn_models)
    F = features(feat_p["cutoff"], feat_p.get("thr", 0.2), feat_p.get("fset", "base"))
    dev_recs = [r for r in recs if r.subject in set(dev)]
    fmodel = build_feature_model(feat_p["kind"], **{k: v for k, v in feat_p.items() if k not in FEAT_KEYS})
    fmodel.fit(np.stack([F[r.file] for r in dev_recs]), np.array([r.label for r in dev_recs]))

    # Đánh giá TEST (một lần)
    win = int(nn_best["win_sec"] * FS)
    nn_test, wp, wy = score_subjects(nn_model, recs, set(test), sig, win)
    te_recs = [r for r in recs if r.subject in set(test) and r.walk == SCORE_WALK]
    f_test = {r.subject: float(p) for r, p in zip(te_recs, fmodel.predict_proba(np.stack([F[r.file] for r in te_recs]))[:, 1])}
    ts = sorted(nn_test)
    yt = np.array([labels[s] for s in ts])
    pt_nn = np.array([nn_test[s] for s in ts]); pt_f = np.array([f_test[s] for s in ts])
    pt = best_w * pt_nn + (1 - best_w) * pt_f
    report = {
        "n_dev_subjects": len(dev), "n_test_subjects": len(test),
        "nn_params": nn_best, "nn_study": nn_study, "nn_study_best_cv": nn_best_val,
        "nn_cv_subject_auc": nn_auc, "nn_final_epochs": ep,
        "feature_params": feat_p, "feature_cv_subject_auc": fbest["cv_subject_auc"],
        "feature_cv_rep_auc": fbest.get("cv_rep_auc"), "nn_seeds": n_seeds, "weight_criterion": "fold_mean_auc",
        "ensemble_weight_nn": best_w, "threshold": best_thr, "dev_oof": oof_metrics,
        "uncertain_delta": best_delta, "dev_oof_band": oof_band,
        "dev_oof_fold_mean_auc": {"ensemble": dec["fold_mean_auc"], "nn": dec["nn_fold_mean_auc"],
                                  "features": dec["feat_fold_mean_auc"]},
        "test_subject": {"ensemble": metrics_at(yt, pt, best_thr), "nn_only": metrics_at(yt, pt_nn, 0.5),
                         "features_only": metrics_at(yt, pt_f, 0.5)},
        "test_band": band_metrics(yt, pt, best_thr, best_delta),
        "test_window_nn": metrics_at(wy, wp, 0.5),
        "test_per_study": {st: metrics_at(yt[m], pt[m], best_thr) for st in ("Ga", "Ju", "Si")
                           if (m := np.array([s.startswith(st) for s in ts])).sum() and len(set(yt[m])) == 2},
        "test_predictions": {s: {"label": int(labels[s]), "p": float(p)} for s, p in zip(ts, pt)},
        "decision_rule": DECISION_RULE,
        "dev_oof_predictions": {s: {"label": int(labels[s]), "fold": int(k), "p_nn": float(a), "p_feat": float(b),
                                    "p": float(c)} for s, k, a, b, c in zip(subs, fk, pn, pf, pe)},
    }
    model_dir = Path("ml/models/v2"); model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.glob("gait_nn*.keras"):
        old.unlink()
    nn_files = []
    for i, m_ in enumerate(nn_models):
        fn_ = f"gait_nn_{i}.keras"
        m_.save(model_dir / fn_)
        nn_files.append(fn_)
    joblib.dump(fmodel, model_dir / "gait_features.joblib")
    (model_dir / "config.json").write_text(json.dumps({
        "channels": ["S1_mt1", "S2_toe", "S3_mt5", "S4_heel"], "fs": FS, "window": win,
        "cutoff": nn_best["cutoff"], "norm": nn_best["norm"], "feature_cutoff": feat_p["cutoff"],
        "feature_thr": feat_p.get("thr", 0.2), "feature_set": feat_p.get("fset", "base"), "nn_models": nn_files,
        "feature_names": FEATURE_NAMES if feat_p.get("fset", "base") == "base" else EXT_FEATURE_NAMES, "ensemble_weight_nn": best_w, "threshold": best_thr,
        "uncertain_delta": best_delta,
    }, indent=2))
    (OUT / "final_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("test_subject", "test_band", "test_window_nn", "test_per_study")}, indent=2))
    (OUT / "final.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("features"); a.add_argument("--trials", type=int, default=300)
    b = sub.add_parser("nn"); b.add_argument("--trials", type=int, default=60); b.add_argument("--timeout-min", type=int, default=240)
    b.add_argument("--skip-bilstm", action="store_true")
    b.add_argument("--study", choices=list(SUGGEST), default="nn")
    b.add_argument("--total-trials", type=int, default=0, help="dừng khi study có đủ số trial này (chạy lại → tiếp tục)")
    c = sub.add_parser("final"); c.add_argument("--nn-seeds", type=int, default=3)
    sub.add_parser("speed", help="thêm bộ kết hợp lót giày + tốc độ đi vào mô hình đã có")
    d = sub.add_parser("features2"); d.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    {"features": cmd_features, "features2": cmd_features2, "nn": cmd_nn, "final": cmd_final,
     "speed": cmd_speed}[args.cmd](args)
    print(f"Thời gian: {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
