"""
gait_models.py — Mô hình cho pipeline v2
=========================================
  * build_nn(...)        : mạng nơ-ron trên cửa sổ tín hiệu (cnn_gru | cnn_gap | bilstm)
  * build_feature_model  : mô hình trên đặc trưng nhịp bước (logreg | rf | hgb | svm)
Đầu ra NN là 1 xác suất P(Parkinson) (sigmoid).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

def _augment_layer():
    import tensorflow as tf
    from tensorflow.keras import layers

    class Augment(layers.Layer):
        """Tăng cường dữ liệu chỉ khi huấn luyện: co giãn biên độ, méo phi tuyến (gamma),
        nhiễu Gauss — mô phỏng khác biệt giữa cảm biến GaitPDB và FSR402."""

        def __init__(self, scale=0.0, gamma=0.0, noise=0.0, **kw):
            super().__init__(**kw)
            self.scale, self.gamma, self.noise = scale, gamma, noise

        def call(self, x, training=None):
            if not training:
                return x
            b = tf.shape(x)[0]; c = tf.shape(x)[2]
            if self.gamma > 0:
                g = tf.exp(tf.random.uniform([b, 1, c], -self.gamma, self.gamma))
                x = tf.sign(x) * tf.pow(tf.abs(x) + 1e-6, g)
            if self.scale > 0:
                x = x * tf.exp(tf.random.normal([b, 1, c], 0.0, self.scale))
            if self.noise > 0:
                x = x + tf.random.normal(tf.shape(x), 0.0, self.noise)
            return x

        def get_config(self):
            return {**super().get_config(), "scale": self.scale, "gamma": self.gamma, "noise": self.noise}

    return Augment


def build_nn(win: int, n_ch: int, arch: str = "cnn_gru", filters: int = 32, kernel: int = 7,
             blocks: int = 3, rnn_units: int = 32, dense: int = 32, dropout: float = 0.3,
             l2: float = 1e-4, lr: float = 1e-3, aug_scale: float = 0.0, aug_gamma: float = 0.0,
             aug_noise: float = 0.0):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = layers.Input((win, n_ch), name="signal")
    x = _augment_layer()(aug_scale, aug_gamma, aug_noise, name="augment")(inp)
    if arch in ("cnn_gru", "cnn_gap"):
        for i in range(blocks):
            f = filters * (2 if i > 0 else 1)
            x = layers.Conv1D(f, kernel, padding="same", kernel_regularizer=reg)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling1D(2)(x)
        if arch == "cnn_gru":
            x = layers.Bidirectional(layers.GRU(rnn_units))(x)
        else:
            x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    elif arch == "bilstm":
        x = layers.Bidirectional(layers.LSTM(rnn_units, return_sequences=True, kernel_regularizer=reg))(x)
        x = layers.BatchNormalization()(x)
        x = layers.LSTM(max(rnn_units // 2, 8), kernel_regularizer=reg)(x)
    else:
        raise ValueError(arch)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout / 2)(x)
    out = layers.Dense(1, activation="sigmoid", name="p_parkinson")(x)
    m = tf.keras.Model(inp, out, name=f"gait_{arch}")
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc")])
    return m


# ---------------------------------------------------------------------------
# Feature model
# ---------------------------------------------------------------------------

def build_feature_model(kind: str = "logreg", **p):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "logreg":
        clf = LogisticRegression(C=p.get("C", 1.0), class_weight="balanced", max_iter=2000)
    elif kind == "svm":
        clf = SVC(C=p.get("C", 1.0), gamma=p.get("gamma", "scale"), probability=True, class_weight="balanced")
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth"),
                                     min_samples_leaf=p.get("min_samples_leaf", 2), max_features=p.get("max_features", "sqrt"),
                                     class_weight="balanced", n_jobs=-1, random_state=0)
    elif kind == "hgb":
        clf = HistGradientBoostingClassifier(learning_rate=p.get("learning_rate", 0.05), max_depth=p.get("max_depth"),
                                             max_leaf_nodes=p.get("max_leaf_nodes", 15), l2_regularization=p.get("l2", 0.0),
                                             min_samples_leaf=p.get("min_samples_leaf", 10), class_weight="balanced", random_state=0)
    else:
        raise ValueError(kind)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
