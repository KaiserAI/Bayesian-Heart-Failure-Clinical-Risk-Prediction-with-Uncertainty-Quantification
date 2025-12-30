import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics
from core.base_model import ProfLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")
EXPERIMENT_NAME = "exp_C_distributions_informed"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Dataset: {DATA_PATH}")
print(f"[INFO] Resultados: {PLOTS_DIR}")

# =============================================================================
# 2. CARGA DE DATOS
# =============================================================================
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), (X_test_raw - mean) / std])

# =============================================================================
# 3. DEFINICIÓN DEL PRIOR INFORMADO (EL MISMO PARA TODAS)
# =============================================================================
# Usamos el conocimiento médico que definiste en el Exp B
# Orden: [Intercept, Age, Anaemia, CPK, Diabetes, EF, HBP, Platelets, SerumCreat, SerumSodium, Sex, Smoking, Time]

custom_sigmas = [
    10.0,  # Intercepto
    5.0,  # Age
    1.0,  # Anaemia
    1.0,  # CPK
    0.1,  # Diabetes (Restrictivo)
    10.0,  # EF
    1.0,  # HBP
    0.5,  # Platelets
    10.0,  # Serum Creatinine
    2.0,  # Serum Sodium
    0.1,  # Sex (Restrictivo)
    0.1,  # Smoking (Restrictivo)
    15.0,  # Time
]
prior_informed = np.array(custom_sigmas)

print("\n--- EJECUTANDO EXPERIMENTO C: GEOMETRÍA DEL PRIOR INFORMADO ---")
print("Probaremos qué forma matemática aprovecha mejor el conocimiento médico.")

dist_types = ["normal", "laplace", "student"]
iterations_list = [2000, 20000, 200000, 2000000]

results_data = []
final_samples = {}

print(f"\n{'Distribución':<12} | {'Iters':<8} | {'Acc':<6} | {'AUC':<6}")
print("-" * 50)

for dist in dist_types:
    for n_iters in iterations_list:
        # AQUI ESTÁ LA CLAVE:
        # Pasamos 'prior_informed' (el array de sigmas) a TODAS las distribuciones.
        # Scipy es inteligente y aplica cada sigma a su peso correspondiente vectorialmente.
        model = ProfLogisticRegression(
            iterations=n_iters,
            proposal_width=0.05,
            prior_sigma=prior_informed,  # <--- USAMOS EL INFORMADO SIEMPRE
            prior_type=dist,
        )

        try:
            model.fit(X_train, y_train)
            metrics = calculate_metrics(
                y_test, model.predict(X_test), model.predict_proba(X_test)
            )

            print(
                f"{dist:<12} | {n_iters:<8} | {metrics['accuracy']:.4f} | {metrics['auc']:.4f}"
            )

            results_data.append(
                {
                    "Distribution": dist,
                    "Iterations": n_iters,
                    "Accuracy": metrics["accuracy"],
                    "AUC": metrics["auc"],
                    "F1": metrics["f1"],
                }
            )

            if n_iters == max(iterations_list):
                final_samples[dist] = model.samples[int(n_iters * 0.2) :]

        except Exception as e:
            print(f"ERROR: {e}")

# =============================================================================
# 4. VISUALIZACIÓN: COMPARATIVA EN VARIABLES CLAVE
# =============================================================================
print("\n--- GENERANDO GRÁFICAS ---")

# Variable Débil: Diabetes (Sigma=0.1)
idx_weak = feature_names.index("diabetes") + 1
# Variable Fuerte: Serum Creatinine (Sigma=10.0)
idx_strong = feature_names.index("serum_creatinine") + 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
colors = {"normal": "blue", "laplace": "red", "student": "green"}

# PLOT 1: DIABETES (Restringida)
for dist, samples in final_samples.items():
    ax1.hist(
        samples[:, idx_weak],
        bins=60,
        density=True,
        histtype="step",
        label=f"{dist.capitalize()} (Inf)",
        color=colors[dist],
        linewidth=2,
    )

ax1.set_title(
    "Efecto en Variable Irrelevante (Diabetes)\n(Sigma=0.1)", fontweight="bold"
)
ax1.set_xlabel("Valor del Peso (w)")
ax1.legend()
ax1.set_xlim(-0.5, 0.5)  # Zoom para ver el pico en cero

# PLOT 2: CREATININA (Libre)
for dist, samples in final_samples.items():
    ax2.hist(
        samples[:, idx_strong],
        bins=60,
        density=True,
        histtype="step",
        label=f"{dist.capitalize()} (Inf)",
        color=colors[dist],
        linewidth=2,
    )

ax2.set_title(
    "Efecto en Variable Importante (Creatinina)\n(Sigma=10.0)", fontweight="bold"
)
ax2.set_xlabel("Valor del Peso (w)")
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "geomatry_comparison_informed.png"), dpi=300)
plt.close()

# =============================================================================
# 5. TABLA RESUMEN
# =============================================================================
df = pd.DataFrame(results_data)
print("\n--- RESUMEN FINAL (AUC) ---")
print(df.pivot(index="Distribution", columns="Iterations", values="AUC"))
