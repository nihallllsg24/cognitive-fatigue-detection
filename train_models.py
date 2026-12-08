"""
Trains the three models described in the report:
  - Personalized SVM  -> keystroke summary stats
  - Bidirectional LSTM -> keystroke sequences (last 10 windows)
  - MLP                -> facial geometry features
Saves everything to ./models/ for the fusion engine / dashboard to load.
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import tensorflow as tf
from tensorflow import keras

os.makedirs("models", exist_ok=True)

df = pd.read_csv("synthetic_fatigue_dataset.csv")

KEY_FEATS = ["avg_flight_time", "std_flight_time", "avg_hold_time", "backspace_rate", "typing_speed_wpm"]
FACE_FEATS = ["avg_ear", "avg_mar", "perclos", "blink_count", "head_pitch"]
SEQ_LEN = 10

# ============================================================
# 1) Personalized SVM on keystroke summary statistics
# ============================================================
X = df[KEY_FEATS].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

svm_scaler = StandardScaler().fit(X_train)
svm = SVC(kernel="rbf", probability=True, C=2.0, gamma="scale")
svm.fit(svm_scaler.transform(X_train), y_train)

svm_acc = accuracy_score(y_test, svm.predict(svm_scaler.transform(X_test)))
print(f"[SVM]  test accuracy: {svm_acc:.4f}")

with open("models/svm_model.pkl", "wb") as f:
    pickle.dump({"model": svm, "scaler": svm_scaler}, f)

# ============================================================
# 2) MLP on facial geometry features (128 -> 64 -> 32 -> 3)
# ============================================================
Xf = df[FACE_FEATS].values
yf = df["label"].values

Xf_train, Xf_test, yf_train, yf_test = train_test_split(
    Xf, yf, test_size=0.15, random_state=42, stratify=yf
)
Xf_train, Xf_val, yf_train, yf_val = train_test_split(
    Xf_train, yf_train, test_size=0.176, random_state=42, stratify=yf_train
)

mlp_scaler = StandardScaler().fit(Xf_train)

mlp = keras.Sequential([
    keras.layers.Input(shape=(len(FACE_FEATS),)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(3, activation="softmax"),
])
mlp.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
mlp.fit(
    mlp_scaler.transform(Xf_train), yf_train,
    validation_data=(mlp_scaler.transform(Xf_val), yf_val),
    epochs=30, batch_size=32, verbose=2,
)

mlp_acc = mlp.evaluate(mlp_scaler.transform(Xf_test), yf_test, verbose=0)[1]
print(f"[MLP]  test accuracy: {mlp_acc:.4f}")

mlp.save("models/mlp_model.h5")
with open("models/mlp_scaler.pkl", "wb") as f:
    pickle.dump(mlp_scaler, f)

# ============================================================
# 3) Bidirectional LSTM on keystroke sequences (per user, per window)
# ============================================================
def build_sequences(df, feats, seq_len):
    X_seq, y_seq = [], []
    for _, g in df.groupby("user_id"):
        g = g.sort_values("t")
        vals = g[feats].values
        labels = g["label"].values
        for i in range(len(g) - seq_len):
            X_seq.append(vals[i:i + seq_len])
            y_seq.append(labels[i + seq_len])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = build_sequences(df, KEY_FEATS, SEQ_LEN)
rng = np.random.default_rng(42)
idx = rng.permutation(len(X_seq))
X_seq, y_seq = X_seq[idx], y_seq[idx]

n = len(X_seq)
split1, split2 = int(n * 0.70), int(n * 0.85)
X_tr, X_vl, X_te = X_seq[:split1], X_seq[split1:split2], X_seq[split2:]
y_tr, y_vl, y_te = y_seq[:split1], y_seq[split1:split2], y_seq[split2:]

lstm_scaler = StandardScaler().fit(X_tr.reshape(-1, len(KEY_FEATS)))

def scale_seq(a):
    shp = a.shape
    return lstm_scaler.transform(a.reshape(-1, shp[-1])).reshape(shp)

X_tr_s, X_vl_s, X_te_s = scale_seq(X_tr), scale_seq(X_vl), scale_seq(X_te)

lstm = keras.Sequential([
    keras.layers.Input(shape=(SEQ_LEN, len(KEY_FEATS))),
    keras.layers.Bidirectional(keras.layers.LSTM(64, return_sequences=True, dropout=0.3)),
    keras.layers.Bidirectional(keras.layers.LSTM(32, dropout=0.2)),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dropout(0.15),
    keras.layers.Dense(3, activation="softmax"),
], name="BidirectionalLSTMFatigueDetector")

lstm.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]

lstm.fit(
    X_tr_s, y_tr,
    validation_data=(X_vl_s, y_vl),
    epochs=40, batch_size=64, callbacks=callbacks, verbose=2,
)

lstm_acc = lstm.evaluate(X_te_s, y_te, verbose=0)[1]
print(f"[LSTM] test accuracy: {lstm_acc:.4f}")

lstm.save("models/lstm_model.h5")
with open("models/lstm_scaler.pkl", "wb") as f:
    pickle.dump(lstm_scaler, f)

print("\nAll three models trained and saved to ./models/")
