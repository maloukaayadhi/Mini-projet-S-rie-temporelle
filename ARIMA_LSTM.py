# ======================================================
# 🚀 Script : hybrid_arima_lstm.py (version corrigée)
# Objectif : Modèle hybride ARIMA + LSTM
# ======================================================

import numpy as np
import pandas as pd
import json
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Charger dataset
# -----------------------------
df = pd.read_csv("data/bts_train.csv")
df = df.rename(columns={df.columns[0]: "date"})
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Identifier colonne Close
close_col = [col for col in df.columns if "Close" in col]
if not close_col:
    raise ValueError("Aucune colonne contenant 'Close' trouvée !")

df["value"] = pd.to_numeric(df[close_col[0]], errors="coerce")

# Nettoyage
df = df.dropna(subset=["date", "value"])
df = df[df["value"] > 0]
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df.reset_index(drop=True)

# Log-transform
df["value_log"] = np.log1p(df["value"])

# -----------------------------
# 2️⃣ ARIMA (tendance)
# -----------------------------
try:
    model_arima = ARIMA(df["value_log"], order=(2, 1, 2))
    arima_fit = model_arima.fit()
    df["arima_pred"] = arima_fit.predict(start=1, end=len(df))
except Exception as e:
    print("Erreur ARIMA :", e)
    exit()

df["arima_pred"] = df["arima_pred"].fillna(method="bfill").fillna(method="ffill")
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

# Résidus
df["residuals"] = df["value_log"] - df["arima_pred"]
df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

# -----------------------------
# 3️⃣ Normalisation des résidus
# -----------------------------
scaler = StandardScaler()
res_scaled = scaler.fit_transform(df[["residuals"]]).reshape(-1)

# -----------------------------
# 4️⃣ Séquences LSTM
# -----------------------------
SEQ_LEN = 30

def create_sequences(data, seq_len=SEQ_LEN):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X).reshape(-1, seq_len, 1), np.array(y)

X, y = create_sequences(res_scaled)

# Split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -----------------------------
# 5️⃣ Modèle LSTM
# -----------------------------
model_lstm = Sequential([
    Input(shape=(SEQ_LEN, 1)),
    LSTM(64),
    Dropout(0.2),
    Dense(1)
])

model_lstm.compile(optimizer="adam", loss="mse")

early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

model_lstm.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# -----------------------------
# 6️⃣ Prédiction hybride
# -----------------------------
lstm_pred = model_lstm.predict(X_test)
lstm_pred_rescaled = scaler.inverse_transform(lstm_pred)

# ARIMA aligné avec la même fenêtre
arima_test = df["arima_pred"].values[-len(lstm_pred):]

# Hybrid
hybrid_pred_log = arima_test + lstm_pred_rescaled.reshape(-1)

# Retour aux valeurs d’origine
hybrid_pred = np.expm1(hybrid_pred_log)

# Valeurs réelles à comparer
y_test_full = df["value_log"].values[-len(hybrid_pred):]
y_test_orig = np.expm1(y_test_full)

# -----------------------------
# 7️⃣ Évaluation
# -----------------------------
rmse = np.sqrt(mean_squared_error(y_test_orig, hybrid_pred))
mae = mean_absolute_error(y_test_orig, hybrid_pred)

print(f"Hybrid ARIMA+LSTM RMSE: {rmse:.4f}")
print(f"Hybrid ARIMA+LSTM MAE:  {mae:.4f}")

# -----------------------------
# 8️⃣ Sauvegarde JSON
# -----------------------------
results = {
    "Hybrid_ARIMA_LSTM": {
        "rmse": float(rmse),
        "mae": float(mae)
    }
}

with open("reports/model_hybrid_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("✅ Résultats sauvegardés dans reports/model_hybrid_results.json")

# -----------------------------
# 9️⃣ Visualisation
# -----------------------------
plt.figure(figsize=(14, 6))
plt.plot(df["date"], df["value"], label="Actual", alpha=0.6)
plt.plot(df["date"].values[-len(hybrid_pred):], hybrid_pred, label="Hybrid ARIMA+LSTM")
plt.title("Prévision Hybrid ARIMA + LSTM")
plt.xlabel("Date")
plt.ylabel("Valeur")
plt.legend()
plt.tight_layout()
plt.show()
