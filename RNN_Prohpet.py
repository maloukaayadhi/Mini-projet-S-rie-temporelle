# PROPHETrnn.py
# Hybrid Prophet + SimpleRNN for BTC project
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# Prophet import (package 'prophet' must be installed)
try:
    from prophet import Prophet
except Exception as e:
    raise ImportError("Le package 'prophet' est requis. Installer via 'pip install prophet' (ou 'pip install prophet==1.1' selon OS).") from e

# ----------------------------
# Config chemins
# ----------------------------
DATA_PATH = "data/bts_train.csv"
REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)
JSON_OUT = os.path.join(REPORTS_DIR, "model_prophet_rnn.json")

# ----------------------------
# 1) Charger dataset
# ----------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
# Renommer la première colonne en date si besoin
df = df.rename(columns={df.columns[0]: "date"})
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Détecter la colonne Close automatiquement
close_cols = [c for c in df.columns if "Close" in c or "close" in c]
if not close_cols:
    raise ValueError(f"Aucune colonne 'Close' trouvée. Colonnes disponibles : {df.columns.tolist()}")
price_col = close_cols[0]
df["value"] = pd.to_numeric(df[price_col], errors="coerce")

# Nettoyage basique
df = df.dropna(subset=["date", "value"])
df = df[df["value"] > 0]  # facultatif mais utile si log-transform
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
df = df.sort_values("date").reset_index(drop=True)

# Log-transform pour stabiliser la variance
df["value_log"] = np.log1p(df["value"])

# ----------------------------
# 2) Prophet - modélisation de la tendance
# ----------------------------
prophet_df = df[["date", "value_log"]].rename(columns={"date": "ds", "value_log": "y"})
model_prophet = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
model_prophet.fit(prophet_df)

# prédictions Prophet sur la même période
future = model_prophet.make_future_dataframe(periods=0, freq='D')
forecast = model_prophet.predict(future)
df["prophet_pred"] = forecast["yhat"].values

# Calcul des résidus (pour le RNN)
df["residuals"] = df["value_log"] - df["prophet_pred"]
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

# ----------------------------
# 3) Normalisation des résidus
# ----------------------------
scaler = StandardScaler()
res_scaled = scaler.fit_transform(df[["residuals"]]).reshape(-1)

# ----------------------------
# 4) Création séquences (RNN)
# ----------------------------
SEQ_LEN = 30
def create_sequences(arr, seq_len=SEQ_LEN):
    X, y = [], []
    for i in range(len(arr) - seq_len):
        X.append(arr[i:i+seq_len])
        y.append(arr[i+seq_len])
    X = np.array(X).reshape(-1, seq_len, 1)
    y = np.array(y)
    return X, y

X, y = create_sequences(res_scaled, SEQ_LEN)
if len(X) == 0:
    raise ValueError("Trop peu de données pour créer des séquences (SEQ_LEN trop grand ou dataset trop petit).")

# Split train/test (80/20)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ----------------------------
# 5) RNN (SimpleRNN)
# ----------------------------
model_rnn = Sequential([
    Input(shape=(SEQ_LEN,1)),
    SimpleRNN(64, return_sequences=False),
    Dropout(0.2),
    Dense(1)
])
model_rnn.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
history = model_rnn.fit(
    X_train, y_train,
    validation_split=0.1 if len(X_train)>10 else 0.0,
    epochs=60,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# ----------------------------
# 6) Prédiction hybride
# ----------------------------
rnn_pred = model_rnn.predict(X_test)
rnn_pred_rescaled = scaler.inverse_transform(rnn_pred)  # shape (n,1)

# aligner la partie Prophet correspondant à la période test
prophet_test = df["prophet_pred"].values[-len(rnn_pred):]

# hybrid log-scale = prophet + rnn_residual
hybrid_pred_log = prophet_test + rnn_pred_rescaled.reshape(-1)

# retour à l'échelle originale
hybrid_pred = np.expm1(hybrid_pred_log)

# valeurs réelles correspondantes
y_test_log = df["value_log"].values[-len(hybrid_pred):]
y_test_orig = np.expm1(y_test_log)

# ----------------------------
# 7) Évaluation
# ----------------------------
rmse = float(np.sqrt(mean_squared_error(y_test_orig, hybrid_pred)))
mae = float(mean_absolute_error(y_test_orig, hybrid_pred))

print(f"Hybrid Prophet+RNN RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# ----------------------------
# 8) Sauvegarde résultats JSON
# ----------------------------
results = {
    "Hybrid_Prophet_RNN": {
        "rmse": rmse,
        "mae": mae,
        "n_train_sequences": int(len(X_train)),
        "n_test_sequences": int(len(X_test)),
        "seq_len": int(SEQ_LEN)
    }
}
with open(JSON_OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)
print(f"✅ Résultats sauvegardés : {JSON_OUT}")

# ----------------------------
# 9) Visualisation
# ----------------------------
plt.figure(figsize=(12,5))
plt.plot(df["date"].values[-len(hybrid_pred):], y_test_orig, label="Actual")
plt.plot(df["date"].values[-len(hybrid_pred):], hybrid_pred, label="Hybrid Prophet+RNN")
plt.title("Hybrid Prophet + RNN")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()
