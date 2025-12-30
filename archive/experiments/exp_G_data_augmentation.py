import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics, print_detailed_metrics
from core.hybrid_model import HybridLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")
EXPERIMENT_NAME = "exp_G_data_augmentation"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

# PARÁMETROS OPTIMIZADOS (De tus experimentos anteriores)
BEST_WIDTH = 0.1  # Ganador Exp F (28% aceptación)
BEST_THRESHOLD = 0.12  # Ganador Exp E (Balance Médico)


# =============================================================================
# 2. GENERADOR DE DATOS SINTÉTICOS (METROPOLIS-HASTINGS)
# =============================================================================
def generate_synthetic_data(X_minority, n_samples_to_generate):
    """Genera datos sintéticos aproximando la minoría con una Gaussiana"""
    mu = np.mean(X_minority, axis=0)
    cov = np.cov(X_minority, rowvar=False)
    # Regularización ligera para estabilidad numérica
    cov += np.eye(len(mu)) * 0.1

    current_x = mu
    samples = []
    # Generamos muchas muestras y descartamos intermedias (thinning) para reducir correlación
    iterations = n_samples_to_generate * 20

    for i in range(iterations):
        proposal_x = current_x + np.random.normal(0, 0.5, size=len(mu))

        # Log-probabilities
        log_p_new = multivariate_normal.logpdf(proposal_x, mean=mu, cov=cov)
        log_p_curr = multivariate_normal.logpdf(current_x, mean=mu, cov=cov)

        # Criterio de aceptación de Metropolis
        if np.log(np.random.rand()) < (log_p_new - log_p_curr):
            current_x = proposal_x

        if i % 20 == 0:
            samples.append(current_x)

    return np.array(samples[:n_samples_to_generate])


# =============================================================================
# 3. CARGA DE DATOS (TRAIN vs TEST REAL)
# =============================================================================
print("--- CARGANDO DATOS ---")
# load_data ya separa un 20% en X_test. ESOS SON LOS DATOS REALES INTOCABLES.
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización (Usando media/std de train para no filtrar info al test)
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std  # Test real normalizado

# =============================================================================
# 4. AUMENTO DE DATOS (SOLO EN TRAIN)
# =============================================================================
print("\n--- EJECUTANDO DATA AUGMENTATION (CLASE 1) ---")
# Solo aumentamos el conjunto de entrenamiento. El test se queda puro.

# Identificar clase minoritaria (Fallecidos = 1) en Train
X_minority = X_train_norm[y_train == 1]
n_minority = len(X_minority)
n_majority = len(X_train_norm[y_train == 0])

# Objetivo: Balancear 50/50
n_to_generate = n_majority - n_minority
print(f"Train Original -> Vivos: {n_majority} | Fallecidos: {n_minority}")
print(f"Generando {n_to_generate} pacientes sintéticos para equilibrar el Train...")

# Generación
X_synthetic = generate_synthetic_data(X_minority, n_to_generate)
y_synthetic = np.ones(n_to_generate)

# Fusión (Real Train + Sintético)
X_train_aug = np.vstack([X_train_norm, X_synthetic])
y_train_aug = np.hstack([y_train, y_synthetic])

# Añadir Intercepto (Bias)
X_train_final = np.hstack([np.ones((X_train_aug.shape[0], 1)), X_train_aug])
# El Test final sigue siendo solo datos REALES (+ intercepto)
X_test_final = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

print(f"Tamaño final de Train (Augmented): {X_train_final.shape[0]}")
print(f"Tamaño final de Test  (Real Only): {X_test_final.shape[0]}")

# =============================================================================
# 5. ENTRENAMIENTO
# =============================================================================
prior_config = {
    0: ("normal", 10.0),
    1: ("normal", 5.0),
    2: ("normal", 1.0),
    3: ("normal", 1.0),
    4: ("laplace", 0.1),
    5: ("normal", 10.0),
    6: ("normal", 1.0),
    7: ("normal", 0.5),
    8: ("normal", 10.0),
    9: ("normal", 2.0),
    10: ("laplace", 0.1),
    11: ("laplace", 0.1),
    12: ("normal", 15.0),
}

print(f"\n--- ENTRENANDO MODELO HÍBRIDO (Width={BEST_WIDTH}) ---")
model = HybridLogisticRegression(
    iterations=20000, proposal_width=BEST_WIDTH, prior_config=prior_config
)

# Entrenamos con la mezcla (Real + Sintético)
model.fit(X_train_final, y_train_aug)

# =============================================================================
# 6. EVALUACIÓN (CRÍTICO: SOLO EN DATOS REALES)
# =============================================================================
# Predecimos sobre X_test_final, que contiene SOLO pacientes reales originales
probs = model.predict_proba(X_test_final)

# Aplicamos el umbral optimizado
preds = (probs >= BEST_THRESHOLD).astype(int)

metrics = calculate_metrics(y_test, preds, probs)
print_detailed_metrics(
    f"MODELO AUGMENTED (Test en Real | Umbral {BEST_THRESHOLD})", metrics
)

# =============================================================================
# 7. VALIDACIÓN VISUAL
# =============================================================================
# Comparamos Ejection Fraction (col 4) y Serum Creatinine (col 7)
idx_ef = 4
idx_sc = 7

plt.figure(figsize=(10, 6))
# Plotear solo los reales fallecidos del Train original
plt.scatter(
    X_minority[:, idx_ef],
    X_minority[:, idx_sc],
    c="red",
    label="Reales (Train)",
    alpha=0.6,
)
# Plotear los sintéticos generados
plt.scatter(
    X_synthetic[:, idx_ef],
    X_synthetic[:, idx_sc],
    c="blue",
    marker="x",
    label="Sintéticos (Augmented)",
    alpha=0.5,
)

plt.xlabel("Ejection Fraction (Norm)")
plt.ylabel("Serum Creatinine (Norm)")
plt.title("Calidad del Data Augmentation\n(¿Se parecen los sintéticos a los reales?)")
plt.legend()
plt.grid(True, alpha=0.3)

save_path = os.path.join(PLOTS_DIR, "augmentation_quality.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"\n[PLOT] Validación guardada en: {save_path}")

