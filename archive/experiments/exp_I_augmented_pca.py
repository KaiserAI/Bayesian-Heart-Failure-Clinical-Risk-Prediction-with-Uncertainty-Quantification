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
EXPERIMENT_NAME = "exp_I_aug_pca"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Parámetros Ganadores Previos
BEST_THRESHOLD = 0.12
N_COMPONENTS = 9  # El mejor de tu Exp H


# =============================================================================
# 2. FUNCIONES DE SOPORTE (AUGMENTATION + PCA)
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
    # SVD sobre Train
    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)
    components = Vt.T[:, :n_comps]

    # Proyectar
    X_train_pca = np.dot(X_train, components)
    X_test_pca = np.dot(X_test, components)

    return X_train_pca, X_test_pca


# =============================================================================
# 3. PIPELINE DE DATOS COMPLETO
# =============================================================================
print("--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, _ = load_data(DATA_PATH)

# A) Normalizar
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# B) Data Augmentation (Solo en Train)
print("\n[1] APLICANDO DATA AUGMENTATION...")
X_min = X_train_norm[y_train == 1]
n_gen = len(X_train_norm[y_train == 0]) - len(X_min)
X_syn = generate_synthetic_data(X_min, n_gen)

X_train_aug = np.vstack([X_train_norm, X_syn])
y_train_aug = np.hstack([y_train, np.ones(n_gen)])
print(f" -> Train aumentado a {len(X_train_aug)} muestras (Balanceado)")

# C) PCA (Ajustado en Train Aumentado)
print(f"\n[2] APLICANDO PCA ({N_COMPONENTS} componentes)...")
X_train_pca, X_test_pca = apply_pca_transform(X_train_aug, X_test_norm, N_COMPONENTS)

# D) Añadir Intercepto
X_train_final = np.hstack([np.ones((X_train_pca.shape[0], 1)), X_train_pca])
X_test_final = np.hstack([np.ones((X_test_pca.shape[0], 1)), X_test_pca])

# =============================================================================
# 4. DEFINICIÓN DE PRIORS "ESTADÍSTICOS"
# =============================================================================
# Estrategia: "Trust the Variance"
# - Intercepto: Normal Libre
# - PC1 - PC3 (Mucha info): Normal(10.0) -> Libertad total
# - PC4 - PC6 (Media info): Normal(2.0)  -> Un poco de control
# - PC7 - PC9 (Poca info):  Laplace(0.5) -> Intentar borrar si es ruido

prior_config = {0: ("normal", 10.0)}  # Intercepto

for i in range(1, N_COMPONENTS + 1):
    if i <= 3:
        prior_config[i] = ("normal", 10.0)  # Componentes principales
    elif i <= 6:
        prior_config[i] = ("normal", 2.0)  # Componentes medios
    else:
        prior_config[i] = ("laplace", 0.5)  # Cola (posible ruido)

print("\n--- ENTRENANDO MODELO FINAL COMBINADO ---")
print("Estrategia Prior: Normal en PC principales, Laplace en los últimos.")

model = HybridLogisticRegression(
    iterations=20000, proposal_width=0.1, prior_config=prior_config
)
model.fit(X_train_final, y_train_aug)

# =============================================================================
# 5. EVALUACIÓN (UMBRAL 0.12)
# =============================================================================
probs = model.predict_proba(X_test_final)
preds = (probs >= BEST_THRESHOLD).astype(int)

metrics = calculate_metrics(y_test, preds, probs)
print_detailed_metrics(
    f"MODELO FINAL (Aug + PCA + Hybrid Prior | T={BEST_THRESHOLD})", metrics
)

# =============================================================================
# 6. VISUALIZACIÓN: ESPACIO PCA
# =============================================================================
# Veremos si el PCA logró separar las clases sintéticas vs reales
plt.figure(figsize=(10, 6))

# Usamos PC1 y PC2 para graficar
# OJO: X_train_final tiene intercepto en col 0. PC1 es col 1, PC2 es col 2.
pc1 = X_train_final[:, 1]
pc2 = X_train_final[:, 2]
labels = y_train_aug

plt.scatter(
    pc1[labels == 0], pc2[labels == 0], c="skyblue", alpha=0.5, label="Vivos (Real)"
)
plt.scatter(
    pc1[labels == 1],
    pc2[labels == 1],
    c="salmon",
    alpha=0.5,
    label="Fallecidos (Real+Sint)",
)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.title("Visualización del Dataset Aumentado en el Espacio PCA")
plt.legend()
plt.grid(True, alpha=0.3)

save_path = os.path.join(PLOTS_DIR, "pca_augmentation_space.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"\n[PLOT] Gráfica guardada en: {save_path}")

