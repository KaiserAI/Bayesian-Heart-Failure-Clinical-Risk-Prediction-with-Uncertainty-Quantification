import os
import pickle
import sys
import numpy as np

# Add project root to path to allow imports from src
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(PROJECT_ROOT)

# --- IMPORTS DE SRC ---
from src.p2logbay.utils import load_data
from src.p2logbay.models import HybridLogisticRegression

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "fallo_cardiaco.csv")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "outputs", "models", "final_model.pkl")

ITERATIONS = 40000
BURN_IN_PERC = 0.10  # 10%

# =============================================================================
# 1. CARGA Y PREPROCESADO (Solo Normalización)
# =============================================================================
print("--- [SIMPLE] INICIANDO ENTRENAMIENTO (PRIOR NORMAL 10.0) ---")
X_train_raw, y_train, x_test, y_test, feature_names = load_data(DATA_PATH)

# Normalización (Media y Desviación Estándar)
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1 # Evitar división por cero
X_train_norm = (X_train_raw - mean) / std

X_train_final = np.hstack([np.ones((X_train_norm.shape[0], 1)), X_train_norm])

# =============================================================================
# 2. CONFIGURACIÓN DEL MODELO
# =============================================================================
# NARRATIVA: Prior Normal centrado en 0 con sigma 10 para TODAS las variables
prior_config = {}
for i in range(X_train_final.shape[1]):
    prior_config[i] = ("normal", 10) # <--- CAMBIADO A 10.0

custom_proposal = 0.1

# =============================================================================
# 3. ENTRENAMIENTO
# =============================================================================
print(f"--- [SIMPLE] Entrenando cadena de {ITERATIONS} iteraciones... ---")
model = HybridLogisticRegression(ITERATIONS, custom_proposal, prior_config)
samples, _ = model.fit(X_train_final, y_train)

# =============================================================================
# 4. CÁLCULO DE RESULTADOS
# =============================================================================
burn_in_idx = int(ITERATIONS * BURN_IN_PERC)
valid_samples = samples[burn_in_idx:]

w_mean = np.mean(valid_samples, axis=0)
w_std = np.std(valid_samples, axis=0)

print(f" -> Entrenamiento finalizado. Muestras válidas: {len(valid_samples)}")

# =============================================================================
# 5. GUARDADO
# =============================================================================
artifacts = {
    "mean": mean,
    "std": std,
    "model_weights_mean": w_mean,
    "model_weights_std": w_std,
    "feature_names": feature_names,
    "config": {"type": "simple_normal", "iterations": ITERATIONS, "sigma": 10.0},
    "x_test": x_test,
    "y_test": y_test
}

with open(MODEL_SAVE_PATH, "wb") as f:
    pickle.dump(artifacts, f)

print(f"\n[EXITO] Modelo guardado en: {MODEL_SAVE_PATH}")