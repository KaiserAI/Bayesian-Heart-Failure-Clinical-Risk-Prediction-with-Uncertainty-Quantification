import os
import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path to allow imports from src
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(PROJECT_ROOT)

# --- IMPORTS DE SRC ---
from src.p2logbay.utils import calculate_metrics, print_detailed_metrics

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
MODEL_LOAD_PATH = os.path.join(PROJECT_ROOT, "outputs", "models", "final_model.pkl")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# =============================================================================
# 1. CARGA DEL MODELO
# =============================================================================
if not os.path.exists(MODEL_LOAD_PATH):
    raise FileNotFoundError("¡No se encuentra el modelo! Ejecuta train_simple.py primero.")

print("--- [INFERENCE] Cargando modelo... ---")
with open(MODEL_LOAD_PATH, "rb") as f:
    artifacts = pickle.load(f)

mean = artifacts["mean"]
std = artifacts["std"]
w_mean = artifacts["model_weights_mean"]
w_std = artifacts["model_weights_std"]
feature_names = artifacts["feature_names"]
X_test = artifacts["x_test"]
y_test = artifacts["y_test"]

# Umbral estándar para Regresión Logística
threshold = 0.42

# =============================================================================
# 2. PIPELINE DE PREDICCIÓN (Solo Normalización)
# =============================================================================

# A) Normalización (Usando params aprendidos en train)
X_test_norm = (X_test - mean) / std

# B) Intercepto
X_test_final = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

# C) Predicción
z = np.dot(X_test_final, w_mean)
z = np.clip(z, -500, 500)
probs = 1 / (1 + np.exp(-z))
preds = (probs >= threshold).astype(int)

# =============================================================================
# 3. REPORTE DE RESULTADOS
# =============================================================================
metrics = calculate_metrics(y_test, preds, probs)
print_detailed_metrics(f"DIAGNÓSTICO FINAL (Umbral {threshold:.2f})", metrics)

# Visualización Matriz
TN, FP, FN, TP = metrics["confusion_matrix"]
cm = np.array([[TN, FP], [FN, TP]])
labels = np.array(
    [
        [f"Sanos OK\n{TN}", f"Falsa Alarma\n{FP}"],
        [f"Fuga Peligrosa\n{FN}", f"Enfermos OK\n{TP}"],
    ]
)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False)
plt.title(f"Inferencia Final\n(Modelo Simple - Prior Normal 10)")
plt.savefig(os.path.join(PLOTS_DIR, "inference_confusion_matrix.png"))
plt.close()

# =============================================================================
# 4. ANÁLISIS DE INFLUENCIA E INCERTIDUMBRE
# =============================================================================
print(f"\n{'=' * 70}")
print(f"   ANÁLISIS DE INFLUENCIA E INCERTIDUMBRE")
print(f"{'=' * 70}")
print(
    f"{'Característica':<25} | {'Influencia (Peso)':<18} | {'Incertidumbre (Std)':<18}"
)
print("-" * 70)

# Intercepto
print(f"{'Intercepto (Base)':<25} | {w_mean[0]:+.4f}            | ± {w_std[0]:.4f}")

# Características
sorted_indices = np.argsort(np.abs(w_mean[1:]))[::-1]

for i in sorted_indices:
    idx_weight = i + 1
    name = feature_names[i]
    weight = w_mean[idx_weight]
    uncertainty = w_std[idx_weight]

    impact = "AUMENTA Riesgo" if weight > 0 else "PROTEGE"
    confidence = "ALTA" if abs(weight) > 2 * uncertainty else "BAJA"

    print(f"{name:<25} | {weight:+.4f} ({impact}) | ± {uncertainty:.4f} ({confidence})")

print("-" * 70)