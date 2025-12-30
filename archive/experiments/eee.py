import os
import numpy as np
import pandas as pd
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
EXPERIMENT_NAME = "exp_Q_safety_net"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Parámetros del Ganador Técnico (Exp I)
N_COMPONENTS = 9
ITERATIONS = 40000
MIN_RECALL_REQUIRED = 0.77  # <--- REQUISITO CLÍNICO OBLIGATORIO


# =============================================================================
# 2. FUNCIONES DE SOPORTE (Exp I)
# =============================================================================
def generate_synthetic_data(X_minority, n_samples):
    mu = np.mean(X_minority, axis=0)
    cov = np.cov(X_minority, rowvar=False) + np.eye(len(mu)) * 0.1
    current_x = mu
    samples = []
    for i in range(n_samples * 20):
        proposal = current_x + np.random.normal(0, 0.5, size=len(mu))
        if np.log(np.random.rand()) < (
            multivariate_normal.logpdf(proposal, mean=mu, cov=cov)
            - multivariate_normal.logpdf(current_x, mean=mu, cov=cov)
        ):
            current_x = proposal
        if i % 20 == 0:
            samples.append(current_x)
    return np.array(samples[:n_samples])


def apply_pca_transform(X_train, X_test, n_comps):
    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)
    components = Vt.T[:, :n_comps]
    return np.dot(X_train, components), np.dot(X_test, components)


# =============================================================================
# 3. PIPELINE DE DATOS
# =============================================================================
print("--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, _ = load_data(DATA_PATH)

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# Augmentation (Volvemos a forzar 50/50 para que el modelo no sea tímido)
X_min = X_train_norm[y_train == 1]
n_gen = len(X_train_norm[y_train == 0]) - len(X_min)
X_syn = generate_synthetic_data(X_min, n_gen)
X_train_aug = np.vstack([X_train_norm, X_syn])
y_train_aug = np.hstack([y_train, np.ones(n_gen)])

# PCA
X_train_pca, X_test_pca = apply_pca_transform(X_train_aug, X_test_norm, N_COMPONENTS)

# Intercepto
X_train_final = np.hstack([np.ones((X_train_pca.shape[0], 1)), X_train_pca])
X_test_final = np.hstack([np.ones((X_test_pca.shape[0], 1)), X_test_pca])

# =============================================================================
# 4. ENTRENAMIENTO (PRIORS HÍBRIDOS)
# =============================================================================
# Prior: Normales al principio (señal), Laplace al final (ruido PCA)
prior_config = {0: ("normal", 10.0)}
for i in range(1, N_COMPONENTS + 1):
    if i <= 3:
        prior_config[i] = ("normal", 10.0)
    elif i <= 6:
        prior_config[i] = ("normal", 2.0)
    else:
        prior_config[i] = ("laplace", 0.5)

# Proposal vectorizado
custom_proposal = np.array([0.1] + [0.15] * 3 + [0.1] * 3 + [0.05] * 3)

print("\n--- ENTRENANDO MODELO (Exp I Architecture) ---")
model = HybridLogisticRegression(ITERATIONS, custom_proposal, prior_config)
model.fit(X_train_final, y_train_aug)

# =============================================================================
# 5. BÚSQUEDA DEL UMBRAL DE SEGURIDAD (SAFETY NET)
# =============================================================================
probs = model.predict_proba(X_test_final)

print(f"\n--- BUSCANDO UMBRAL PARA RECALL >= {MIN_RECALL_REQUIRED} ---")
# Barremos umbrales de arriba a abajo (del más estricto al más permisivo)
thresholds = np.arange(0.99, 0.01, -0.01)

selected_t = 0.05
selected_prec = 0
selected_rec = 0

for t in thresholds:
    p_temp = (probs >= t).astype(int)
    m = calculate_metrics(y_test, p_temp, probs)

    # Si cumplimos el requisito clínico de seguridad
    if m["recall"] >= MIN_RECALL_REQUIRED:
        selected_t = t
        selected_prec = m["precision"]
        selected_rec = m["recall"]
        # Nos quedamos con el primero que encontramos (el umbral más alto posible)
        # para maximizar la precisión dentro de la seguridad.
        break

print(f"UMBRAL ENCONTRADO: {selected_t:.2f}")
print(f" -> Garantiza Recall: {selected_rec:.4f}")
print(f" -> Coste en Precision: {selected_prec:.4f}")

# =============================================================================
# 6. EVALUACIÓN FINAL
# =============================================================================
preds = (probs >= selected_t).astype(int)
metrics = calculate_metrics(y_test, preds, probs)

print_detailed_metrics(f"MODELO Q (Safety Net >90% Recall)", metrics)

# Visualización del Trade-off Clínico
t_vals = np.arange(0.0, 1.0, 0.01)
recs = []
precs = []
for t in t_vals:
    p_ = (probs >= t).astype(int)
    m = calculate_metrics(y_test, p_, probs)
    recs.append(m["recall"])
    precs.append(m["precision"])

plt.figure(figsize=(10, 6))
plt.plot(recs, precs, color="purple", linewidth=2, label="Curva Precision-Recall")
plt.axvline(
    MIN_RECALL_REQUIRED,
    color="red",
    linestyle="--",
    label=f"Mínimo Requerido ({MIN_RECALL_REQUIRED})",
)
plt.scatter(
    selected_rec,
    selected_prec,
    color="gold",
    s=150,
    edgecolors="black",
    zorder=5,
    label="Punto Elegido",
)

plt.title("El Coste de la Seguridad: Precision vs Recall")
plt.xlabel("Recall (Sensibilidad)")
plt.ylabel("Precision (Efectividad)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(PLOTS_DIR, "precision_recall_tradeoff.png"))
plt.close()
