import json
import os

# -----------------------------
# Dossier où se trouvent les JSON
# -----------------------------
REPORTS_DIR = "reports"

# Les trois fichiers à fusionner
FILES = [
    "model_hybrid_results.json",
    "model_lstm_gru.json",
    "model_prophet_rnn.json"
]

OUTPUT_FILE = "combined_reports.json"
combined = {}

print("Chargement des fichiers JSON dans 'reports/'...\n")

for filename in FILES:
    file_path = os.path.join(REPORTS_DIR, filename)

    if not os.path.exists(file_path):
        print(f"Fichier manquant : {file_path}")
        continue

    try:
        with open(file_path, "r") as f:
            content = json.load(f)

        # nom de section dans le fichier final
        section = filename.replace(".json", "")

        combined[section] = content

        print(f"Ajoute : {filename}")

    except Exception as e:
        print(f"Erreur lors du chargement de {filename} : {e}")

# -----------------------------
# Sauvegarder le fichier fusionné
# -----------------------------
with open(OUTPUT_FILE, "w") as f:
    json.dump(combined, f, indent=4)

print(f"\nFichier combine genere : {OUTPUT_FILE}")
