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
EXPERIMENT_NAME = "exp_J_optimization"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

# PARÁMETROS FINALES
N_CHAINS = 5  # 5 Exploradores
ITERATIONS = 40000  # 200k muestras totales
BURN_IN = 10000
BEST_THRESHOLD = 0.12  # El umbral calibrado
N_COMPONENTS = 9  # El mejor PCA


# =============================================================================
# 2. GENERADOR GAUSSIANO CON METROPOLIS-HASTINGS
# =============================================================================
def generate_synthetic_data_gaussian_mcmc(X_minority, n_samples):
    """
    Genera datos sintéticos sampleando de una distribución Gaussiana
    usando Metropolis-Hastings.
    Esto permite generalizar mejor (rellenar huecos) que el KDE en datasets pequeños.
    """
    # 1. Ajustar Gaussiana (Media y Covarianza)
    mu = np.mean(X_minority, axis=0)
    cov = np.cov(X_minority, rowvar=False)
    # Regularización para evitar matrices singulares
    cov += np.eye(len(mu)) * 0.1

    # 2. MCMC Sampling
    current_x = mu
    samples = []
    # Thinning: 1 de cada 30 pasos para descorrelacionar
    steps_per_sample = 30
    total_steps = n_samples * steps_per_sample

    print(f"   -> Generando {n_samples} muestras con MH-Gaussian...")

    # Escala del salto adaptada a la varianza de los datos
    step_scale = np.sqrt(np.diag(cov)) * 0.5

    for i in range(total_steps):
        # Proposal: Salto aleatorio
        proposal_x = current_x + np.random.normal(0, 1, size=len(mu)) * step_scale

        # Target: Log-Posterior (Multivariate Normal)
        log_p_new = multivariate_normal.logpdf(proposal_x, mean=mu, cov=cov)
        log_p_curr = multivariate_normal.logpdf(current_x, mean=mu, cov=cov)

        # Aceptación Metropolis
        if np.log(np.random.rand()) < (log_p_new - log_p_curr):
            current_x = proposal_x

        if i % steps_per_sample == 0:
            samples.append(current_x)

    return np.array(samples[:n_samples])


def apply_pca_transform(X_train, X_test, n_comps):
    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)
    components = Vt.T[:, :n_comps]
    return np.dot(X_train, components), np.dot(X_test, components)


# =============================================================================
# 3. PIPELINE DE DATOS (AUGMENTATION -> PCA)
# =============================================================================
print("--- PREPARANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, _ = load_data(DATA_PATH)

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# A) Augmentation (Gaussian MCMC)
X_min = X_train_norm[y_train == 1]
n_gen = len(X_train_norm[y_train == 0]) - len(X_min)
X_syn = generate_synthetic_data_gaussian_mcmc(X_min, n_gen)

X_train_aug = np.vstack([X_train_norm, X_syn])
y_train_aug = np.hstack([y_train, np.ones(n_gen)])

# B) PCA
print(f"   -> Aplicando PCA ({N_COMPONENTS} componentes)...")
X_train_pca, X_test_pca = apply_pca_transform(X_train_aug, X_test_norm, N_COMPONENTS)

# C) Intercepto
X_train_final = np.hstack([np.ones((X_train_pca.shape[0], 1)), X_train_pca])
X_test_final = np.hstack([np.ones((X_test_pca.shape[0], 1)), X_test_pca])

# =============================================================================
# 4. CONFIGURACIÓN DEL MODELO (PRIOR + PROPOSAL)
# =============================================================================
# Proposal Adaptativo (Más grande para componentes principales, pequeño para ruido)
custom_proposal = np.array([0.1] + [0.15] * 3 + [0.1] * 3 + [0.05] * 3)

# Prior Híbrido Jerárquico sobre PCA
prior_config = {0: ("normal", 10.0)}
for i in range(1, N_COMPONENTS + 1):
    if i <= 3:
        prior_config[i] = ("normal", 10.0)  # PC1-3: Libres
    elif i <= 6:
        prior_config[i] = ("normal", 2.0)  # PC4-6: Controlados
    else:
        prior_config[i] = ("laplace", 0.5)  # PC7-9: Sparsity

# =============================================================================
# 5. ENSEMBLE MCMC (5 CADENAS)
# =============================================================================
print(f"\n--- ENTRENANDO ENSEMBLE ({N_CHAINS} Cadenas) ---")
all_samples = []

for i in range(N_CHAINS):
    np.random.seed(42 + i)
    print(f" -> Cadena {i + 1}...", end=" ")

    model = HybridLogisticRegression(
        iterations=ITERATIONS, proposal_width=custom_proposal, prior_config=prior_config
    )

    s, _, _ = model.fit(X_train_final, y_train_aug)
    all_samples.append(s[BURN_IN:])  # Guardamos solo post-burnin
    print("OK")

# Promedio Maestro
mega_posterior = np.vstack(all_samples)
w_master = np.mean(mega_posterior, axis=0)


# =============================================================================
# 6. EVALUACIÓN Y VALIDACIÓN
# =============================================================================
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


probs = sigmoid(np.dot(X_test_final, w_master))
preds = (probs >= BEST_THRESHOLD).astype(int)

metrics = calculate_metrics(y_test, preds, probs)
print_detailed_metrics(f"MODELO FINAL OPTIMIZADO (Gauss-MCMC + Ensemble)", metrics)

# Plot de Convergencia PC1
plt.figure(figsize=(10, 5))
for i in range(N_CHAINS):
    plt.plot(all_samples[i][:, 1], alpha=0.5, linewidth=0.5, label=f"Cadena {i + 1}")
plt.title("Convergencia del Ensemble (PC1)")
plt.legend()
plt.savefig(os.path.join(PLOTS_DIR, "ensemble_convergence.png"))
plt.close()

# Plot de Augmentation (Validación visual)
# Usamos las variables originales normalizadas (antes de PCA) para ver la forma
idx_x, idx_y = 4, 7  # EF vs Creatinina
plt.figure(figsize=(8, 5))
plt.scatter(X_min[:, idx_x], X_min[:, idx_y], c="red", label="Reales")
plt.scatter(
    X_syn[:, idx_x],
    X_syn[:, idx_y],
    c="blue",
    marker="x",
    alpha=0.5,
    label="Sintéticos (Gauss-MCMC)",
)
plt.title("Calidad de Datos Sintéticos (Aproximación Gaussiana)")
plt.legend()
plt.savefig(os.path.join(PLOTS_DIR, "gaussian_augmentation.png"))
plt.close()

print(f"\n[INFO] Gráficas guardadas en {PLOTS_DIR}")
