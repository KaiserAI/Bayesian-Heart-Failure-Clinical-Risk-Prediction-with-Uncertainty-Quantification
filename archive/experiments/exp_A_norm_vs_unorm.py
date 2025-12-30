import os
import numpy as np
import matplotlib.pyplot as plt

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics
from core.base_model import ProfLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS Y CARPETAS
# =============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Ruta a los datos (Subimos un nivel '..' porque estamos en experiments/)
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

# Ruta para guardar los plots: experiments/plots/exp_A_norm_vs_unorm/
EXPERIMENT_NAME = "exp_A_norm_vs_unorm"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)

# Crear la carpeta de plots si no existe
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Datos: {DATA_PATH}")
print(f"[INFO] Guardando resultados en: {PLOTS_DIR}")

ITERATIONS = 10000
PROPOSAL_WIDTH = 0.1

print("\n--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# =============================================================================
# CASO 1: SIN NORMALIZAR (RAW)
# =============================================================================
print("\nRunning CASO 1: Datos CRUDOS...")
# Solo añadimos intercepto
X_train_raw_bias = np.hstack([np.ones((X_train_raw.shape[0], 1)), X_train_raw])
X_test_raw_bias = np.hstack([np.ones((X_test_raw.shape[0], 1)), X_test_raw])

model_raw = ProfLogisticRegression(iterations=ITERATIONS, proposal_width=PROPOSAL_WIDTH)
samples_raw, w_mean_raw, w_std_raw = model_raw.fit(X_train_raw_bias, y_train)

# Evaluar
metrics_raw = calculate_metrics(
    y_test, model_raw.predict(X_test_raw_bias), model_raw.predict_proba(X_test_raw_bias)
)
print(f"Accuracy (Raw): {metrics_raw['accuracy']:.4f}")

# =============================================================================
# CASO 2: NORMALIZADO (Z-SCORE)
# =============================================================================
print("\nRunning CASO 2: Datos NORMALIZADOS...")
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1  # Seguridad

X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# Añadir intercepto
X_train_norm_bias = np.hstack([np.ones((X_train_norm.shape[0], 1)), X_train_norm])
X_test_norm_bias = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

model_norm = ProfLogisticRegression(
    iterations=ITERATIONS, proposal_width=PROPOSAL_WIDTH
)
samples_norm, w_mean_norm, w_std_norm = model_norm.fit(X_train_norm_bias, y_train)

metrics_norm = calculate_metrics(
    y_test,
    model_norm.predict(X_test_norm_bias),
    model_norm.predict_proba(X_test_norm_bias),
)
print(f"Accuracy (Norm): {metrics_norm['accuracy']:.4f}")

# =============================================================================
# VISUALIZACIÓN Y GUARDADO
# =============================================================================
print("\n--- GENERANDO GRÁFICAS ---")

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# Elegimos una variable con escala grande en raw, ej: Creatinine Phosphokinase (idx 2 + 1 bias = 3)
idx_feat = 3
feat_name = feature_names[idx_feat - 1]

# Gráfica Raw
axes[0].plot(samples_raw[:, idx_feat], color="red", alpha=0.6, linewidth=1)
axes[0].set_title(
    f"Traza en Datos CRUDOS: {feat_name} (Probablemente atascado o saltos gigantes)",
    fontweight="bold",
)
axes[0].set_ylabel("Valor del Peso")

# Gráfica Normalizada
axes[1].plot(samples_norm[:, idx_feat], color="green", alpha=0.6, linewidth=1)
axes[1].set_title(
    f"Traza en Datos NORMALIZADOS: {feat_name} (Mezcla saludable)", fontweight="bold"
)
axes[1].set_ylabel("Valor del Peso")
axes[1].set_xlabel("Iteraciones")

plt.tight_layout()

# --- GUARDAR IMAGEN ---
filename = "trace_comparison.png"
save_path = os.path.join(PLOTS_DIR, filename)

plt.savefig(save_path, dpi=300)  # dpi=300 para alta calidad
plt.close()  # Cerramos la figura para liberar memoria y evitar errores de display

print(f"[PLOT] Gráfica guardada exitosamente en:\n -> {save_path}")
print(
    calculate_metrics(
        y_test,
        model_norm.predict(X_test_norm_bias),
        model_norm.predict_proba(X_test_norm_bias),
    )
)
