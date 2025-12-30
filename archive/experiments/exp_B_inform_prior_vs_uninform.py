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
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

# Nombre del experimento para la carpeta de salida
EXPERIMENT_NAME = "exp_B_inform_prior_vs_uninform"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Guardando resultados en: {PLOTS_DIR}")

# =============================================================================
# 2. PREPARACIÓN DE DATOS
# =============================================================================
print("\n--- CARGANDO Y NORMALIZANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización Z-Score
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

# Añadir Intercepto y Normalizar
# X_train = [1, (x-mean)/std]
X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), (X_test_raw - mean) / std])

# =============================================================================
# 3. DEFINICIÓN DE PRIORS (LA HIPÓTESIS)
# =============================================================================

# A) NO INFORMADO: Sigma=10 (Incertidumbre total, "Flat Prior")
prior_uninformed = 10.0

# B) INFORMADO: Sigmas específicos (Conocimiento Médico)
# Orden asumido: [Intercept, Age, Anaemia, CPK, Diabetes, EF, HBP, Platelets, SerumCreat, SerumSodium, Sex, Smoking, Time]
# Nota: Ajusta estos valores si el orden de tus features cambia
custom_sigmas = [
    10.0,  # Intercepto
    5.0,  # Age
    1.0,  # Anaemia
    1.0,  # CPK
    0.1,  # Diabetes (Restrictivo -> Creemos que NO influye)
    10.0,  # EF (Libre -> Creemos que SÍ influye)
    1.0,  # HBP
    0.5,  # Platelets
    10.0,  # Serum Creatinine
    2.0,  # Serum Sodium
    0.1,  # Sex
    0.1,  # Smoking
    15.0,  # Time
]
prior_informed = np.array(custom_sigmas)

# =============================================================================
# 4. EJECUCIÓN (GRID SEARCH PEQUEÑO)
# =============================================================================
iterations_list = [2000, 20000, 200000, 2000000]
results = []
models_cache = {}  # Para guardar los modelos y plotear después

print(f"\n{'Caso':<15} | {'Iters':<6} | {'Prior Type':<15} | {'Acc':<6} | {'AUC':<6}")
print("-" * 70)

for iters in iterations_list:
    # --- MODELO NO INFORMADO ---
    model_un = ProfLogisticRegression(
        iterations=iters, proposal_width=0.1, prior_sigma=prior_uninformed
    )
    model_un.fit(X_train, y_train)
    m_un = calculate_metrics(
        y_test, model_un.predict(X_test), model_un.predict_proba(X_test)
    )

    print(
        f"{'No Informado':<15} | {iters:<6} | {'Normal(10)':<15} | {m_un['accuracy']:.4f} | {m_un['auc']:.4f}"
    )

    # Guardamos para análisis
    key_un = f"Uninformed_{iters}"
    models_cache[key_un] = model_un

    # --- MODELO INFORMADO ---
    model_in = ProfLogisticRegression(
        iterations=iters, proposal_width=0.1, prior_sigma=prior_informed
    )
    model_in.fit(X_train, y_train)
    m_in = calculate_metrics(
        y_test, model_in.predict(X_test), model_in.predict_proba(X_test)
    )

    print(
        f"{'Informado':<15} | {iters:<6} | {'Normal(Custom)':<15} | {m_in['accuracy']:.4f} | {m_in['auc']:.4f}"
    )

    key_in = f"Informed_{iters}"
    models_cache[key_in] = model_in

# =============================================================================
# 5. VISUALIZACIÓN Y GUARDADO
# =============================================================================
print("\n--- GENERANDO GRÁFICAS ---")

# Buscamos el índice de la variable 'diabetes' para ver su convergencia
try:
    # +1 porque feature_names no tiene el intercepto, pero X_train sí (columna 0)
    idx_feat = feature_names.index("diabetes") + 1
    feat_name = "Diabetes"
except ValueError:
    idx_feat = 5  # Fallback por si acaso
    feat_name = "Feature 5"

fig, ax = plt.subplots(figsize=(12, 6))

# Recuperamos los modelos de 2000 iteraciones (Corto plazo)
model_un_short = models_cache["Uninformed_2000"]
model_in_short = models_cache["Informed_2000"]

# Plot No Informado (Azul)
ax.plot(
    model_un_short.samples[:, idx_feat],
    label="No Informado (Sigma=10)",
    color="blue",
    alpha=0.5,
    linewidth=1,
)

# Plot Informado (Negro/Oscuro)
ax.plot(
    model_in_short.samples[:, idx_feat],
    label="Informado (Sigma=0.1)",
    color="black",
    alpha=0.9,
    linewidth=1.5,
)

ax.set_title(
    f"Impacto del Prior en la Convergencia: Variable '{feat_name}'\n(Sigma=10 vs Sigma=0.1)",
    fontsize=14,
)
ax.set_ylabel("Valor del Peso (w)")
ax.set_xlabel("Iteraciones")
ax.legend()
ax.grid(True, alpha=0.3)

# --- GUARDAR ---
filename = "convergence_comparison_diabetes.png"
save_path = os.path.join(PLOTS_DIR, filename)
plt.savefig(save_path, dpi=300)
plt.close()

print(f"[PLOT] Gráfica guardada exitosamente en:\n -> {save_path}")
