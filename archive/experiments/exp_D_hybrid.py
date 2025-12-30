import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics, print_detailed_metrics
from core.hybrid_model import HybridLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

# Guardado
EXPERIMENT_NAME = "exp_D_hybrid_final"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Parámetros MCMC
ITERATIONS = 50000
PROPOSAL_WIDTH = 0.05

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Resultados: {PLOTS_DIR}")

# =============================================================================
# 2. CARGA DE DATOS
# =============================================================================
print("\n--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), (X_test_raw - mean) / std])

# =============================================================================
# 3. CONFIGURACIÓN DEL MODELO HÍBRIDO
# =============================================================================
# Estrategia derivada de Exp C:
# - Laplace para variables que queremos borrar (ruido)
# - Normal para variables que queremos conservar (señal)

prior_config = {
    0: ("normal", 10.0),  # Intercepto
    1: ("normal", 5.0),  # Age
    2: ("normal", 1.0),  # Anaemia
    3: ("normal", 1.0),  # CPK
    4: ("laplace", 0.1),  # Diabetes (Ruido -> Laplace)
    5: ("normal", 10.0),  # EF (Fuerte -> Normal)
    6: ("normal", 1.0),  # HBP
    7: ("normal", 0.5),  # Platelets
    8: ("normal", 10.0),  # Serum Creatinine (Fuerte -> Normal)
    9: ("normal", 2.0),  # Serum Sodium
    10: ("laplace", 0.1),  # Sex (Ruido -> Laplace)
    11: ("laplace", 0.1),  # Smoking (Ruido -> Laplace)
    12: ("normal", 15.0),  # Time
}

print("\n--- ENTRENANDO MODELO HÍBRIDO ---")
model = HybridLogisticRegression(
    iterations=ITERATIONS, proposal_width=PROPOSAL_WIDTH, prior_config=prior_config
)

samples, w_mean, w_std = model.fit(X_train, y_train)

# =============================================================================
# 4. EVALUACIÓN CON AJUSTE DE UMBRAL (CALIBRACIÓN)
# =============================================================================
probs = model.predict_proba(X_test)

# --- AQUÍ ESTÁ EL TRUCO ---
# En medicina, a veces preferimos pecar de precavidos.
# Bajamos el umbral a 0.3 (30%): Si hay un 30% de riesgo, lo marcamos como Fallo.
NEW_THRESHOLD = 0.15

# Generamos las predicciones binarias manualmente
preds_tuned = (probs >= NEW_THRESHOLD).astype(int)

# Calculamos métricas con las predicciones AJUSTADAS
metrics = calculate_metrics(y_test, preds_tuned, probs)

print_detailed_metrics(f"MODELO HÍBRIDO (Umbral {NEW_THRESHOLD})", metrics)

# ... (El código de entrenamiento anterior se mantiene igual) ...

# =============================================================================
# 5. VISUALIZACIÓN MEJORADA: SUPERPOSICIÓN (OVERLAY)
# =============================================================================
print("\n--- GENERANDO GRÁFICA COMPARATIVA ---")

# 1. Búsqueda automática de índices (para asegurar que graficamos lo correcto)
# Nota: samples tiene [Intercepto, Feature1, Feature2...]
# feature_names solo tiene [Feature1, Feature2...]
try:
    # Sumamos 1 porque samples[:,0] es el intercepto
    idx_laplace = feature_names.index("diabetes") + 1
    idx_normal = feature_names.index("serum_creatinine") + 1

    print(
        f"Visualizando: Diabetes (idx {idx_laplace}) vs Creatinina (idx {idx_normal})"
    )
except ValueError:
    print(
        "[ERROR] No se encontraron las columnas por nombre. Usando índices por defecto."
    )
    idx_laplace = 5
    idx_normal = 9

# 2. Configuración de la Gráfica
plt.figure(figsize=(10, 7))

# --- Variable 'Ruido' (Diabetes) - Prior Laplace ---
# Usamos 'density=True' para que el área sume 1 y sean comparables
plt.hist(
    samples[:, idx_laplace],
    bins=70,
    density=True,
    color="red",
    alpha=0.3,
    label="Diabetes (Prior: Laplace 0.1)",
    histtype="stepfilled",
    edgecolor="red",
    linewidth=2,
)

# --- Variable 'Señal' (Creatinina) - Prior Normal ---
plt.hist(
    samples[:, idx_normal],
    bins=70,
    density=True,
    color="blue",
    alpha=0.3,
    label="Creatinina (Prior: Normal 10.0)",
    histtype="stepfilled",
    edgecolor="blue",
    linewidth=2,
)

# 3. Decoración para entender la historia
plt.axvline(
    0, color="black", linestyle="--", linewidth=2, alpha=0.8, label="Cero (Sin Efecto)"
)

# Títulos y Leyendas
plt.title(
    "Comparativa de Efecto: Selección de Variables (Laplace) vs Peso Libre (Normal)",
    fontsize=12,
)
plt.xlabel("Valor del Peso (w) - Importancia en la predicción", fontsize=10)
plt.ylabel("Densidad de Probabilidad (Certeza del modelo)", fontsize=10)
plt.legend(loc="upper right", frameon=True)
plt.grid(True, alpha=0.2)

# Ajustamos el eje X para ver bien la zona central, pero dejando ver si la creatinina se aleja
# Un rango de -2 a +2 suele ser suficiente para datos normalizados
plt.xlim(-3, 3)

# Guardar
save_path = os.path.join(PLOTS_DIR, "hybrid_overlay_comparison.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"[INFO] Gráfica superpuesta guardada en: {save_path}")
