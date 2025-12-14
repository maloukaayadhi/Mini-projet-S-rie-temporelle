# ======================================================
# 🚀 Script : LSTM_GRU.py
# Objectif : Comparer LSTM vs GRU sur la série bts_train.csv
# ======================================================

import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense
from tensorflow.keras.optimizers import Adam
import json

# ----------------------------
# 1️⃣ Charger dataset
# ----------------------------
data_path = "data/bts_train.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Fichier introuvable : {data_path}")

df = pd.read_csv(data_path)

# Renommer date si nécessaire
df = df.rename(columns={df.columns[0]: "date"})
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Trouver colonne "Close"
close_col = [c for c in df.columns if "Close" in c or "close" in c]

if not close_col:
    raise ValueError(f"❌ Aucune colonne 'Close' trouvée. Colonnes actuelles : {df.columns.tolist()}")

df["price"] = pd.to_numeric(df[close_col[0]], errors="coerce")

# Nettoyage
df = df.dropna(subset=["price", "date"])
df = df.sort_values("date").reset_index(drop=True)

# Normalisation
scaler = MinMaxScaler()
df["scaled"] = scaler.fit_transform(df[["price"]])

# ----------------------------
# 2️⃣ Création des séquences
# ----------------------------
def create_sequences(data, seq_len=30):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)

SEQ_LEN = 30
X, y = create_sequences(df["scaled"].values, seq_len=SEQ_LEN)

# Reshape
X = X.reshape((X.shape[0], SEQ_LEN, 1))

# Split train/test
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ----------------------------
# 3️⃣ Modèle LSTM
# ----------------------------
model_lstm = Sequential([
    LSTM(32, input_shape=(SEQ_LEN, 1)),
    Dense(1)
])
model_lstm.compile(optimizer=Adam(0.0005), loss="mse")

history_lstm = model_lstm.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=16,
    verbose=1
)

pred_lstm = model_lstm.predict(X_test).flatten()
pred_lstm_rescaled = scaler.inverse_transform(pred_lstm.reshape(-1,1)).flatten()

# ----------------------------
# 4️⃣ Modèle GRU
# ----------------------------
model_gru = Sequential([
    GRU(32, input_shape=(SEQ_LEN, 1)),
    Dense(1)
])
model_gru.compile(optimizer=Adam(0.0005), loss="mse")

history_gru = model_gru.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=16,
    verbose=1
)

pred_gru = model_gru.predict(X_test).flatten()
pred_gru_rescaled = scaler.inverse_transform(pred_gru.reshape(-1,1)).flatten()

# ----------------------------
# 5️⃣ Scores
# ----------------------------
y_true = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()

scores = {
    "LSTM": {
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred_lstm_rescaled))),
        "mae":  float(mean_absolute_error(y_true, pred_lstm_rescaled))
    },
    "GRU": {
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred_gru_rescaled))),
        "mae":  float(mean_absolute_error(y_true, pred_gru_rescaled))
    }
}

print("\n📊 Scores :")
print(json.dumps(scores, indent=4))

# ----------------------------
# 6️⃣ Sauvegarde JSON dans reports/
# ----------------------------
os.makedirs("reports", exist_ok=True)
with open("reports/model_lstm_gru.json", "w") as f:
    json.dump(scores, f, indent=4)

print("\n✅ Résultats sauvegardés dans reports/model_lstm_gru.json")

# ----------------------------
# 7️⃣ Visualisation
# ----------------------------
plt.figure(figsize=(12,5))
plt.plot(df["date"].values[-len(y_true):], y_true, label="Actual")
plt.plot(df["date"].values[-len(pred_lstm_rescaled):], pred_lstm_rescaled, label="LSTM")
plt.plot(df["date"].values[-len(pred_gru_rescaled):], pred_gru_rescaled, label="GRU")
plt.title("Comparaison LSTM vs GRU")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()
