import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics
from core.base_model import ProfLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN (SEED Y RUTAS)
# =============================================================================
# Seed fijo para reproducibilidad
np.random.seed(42)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

# Configuración de salida
EXPERIMENT_NAME = "exp_C_distributions"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Dataset: {DATA_PATH}")
print(f"[INFO] Resultados: {PLOTS_DIR}")

# =============================================================================
# 2. CARGA DE DATOS (MANTENIENDO 'TIME')
# =============================================================================
print("\n--- CARGANDO Y NORMALIZANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización estándar
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), (X_test_raw - mean) / std])

print(f"Variables en uso ({len(feature_names)}): {feature_names}")

# =============================================================================
# 3. DEFINICIÓN DEL EXPERIMENTO
# =============================================================================
# Probamos distintas geometrías de Prior
dist_types = ["normal", "laplace", "student", "uniform"]

# Probamos distintas longitudes de cadena (como pediste)
iterations_list = [2000, 20000, 100000]

results_data = []
# Cache para guardar las muestras de la iteración más larga para los plots
final_samples = {}

print(f"\n--- INICIANDO GRID SEARCH (Dist x Iters) ---")
print(f"{'Distribución':<12} | {'Iters':<8} | {'Acc':<6} | {'AUC':<6}")
print("-" * 50)

for dist in dist_types:
    for n_iters in iterations_list:
        # Instanciar Modelo
        # Usamos sigma=1.0 para comparar la forma de la distribución en igualdad de condiciones
        # (Salvo uniform que ignora sigma)
        model = ProfLogisticRegression(
            iterations=n_iters, proposal_width=0.05, prior_sigma=1.0, prior_type=dist
        )

        try:
            model.fit(X_train, y_train)

            # Evaluar
            probs = model.predict_proba(X_test)
            preds = model.predict(X_test)
            metrics = calculate_metrics(y_test, preds, probs)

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

            # Guardamos las muestras SOLO si es la corrida más larga (para ver la forma final convergida)
            if n_iters == max(iterations_list):
                final_samples[dist] = model.samples[int(n_iters * 0.2) :]  # Post-burnin

        except Exception as e:
            print(f"ERROR con {dist}-{n_iters}: {e}")

# =============================================================================
# 4. VISUALIZACIÓN DE RESULTADOS
# =============================================================================
print("\n--- GENERANDO GRÁFICAS ---")

# Seleccionamos dos variables para contrastar
# 1. Una fuerte (Serum Creatinine) donde los datos mandan
# 2. Una débil (Diabetes) donde el prior manda
idx_strong = feature_names.index("serum_creatinine") + 1
idx_weak = feature_names.index("diabetes") + 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

colors = {"normal": "blue", "laplace": "red", "student": "green", "uniform": "gray"}
styles = {"normal": "-", "laplace": "-", "student": "--", "uniform": ":"}

# --- PLOT 1: Variable Débil (Diabetes) ---
for dist, samples in final_samples.items():
    data = samples[:, idx_weak]
    ax1.hist(
        data,
        bins=50,
        density=True,
        histtype="step",
        label=f"{dist.capitalize()}",
        color=colors[dist],
        linewidth=2,
        linestyle=styles[dist],
    )

ax1.set_title(
    f"Distribución Posterior: Diabetes (Variable Débil)\n(Comparativa de Geometrías)",
    fontsize=11,
)
ax1.set_xlabel("Valor del Peso (w)")
ax1.set_ylabel("Densidad")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_xlim(-2, 2)  # Zoom cerca del cero para ver si Laplace hace pico

# --- PLOT 2: Variable Fuerte (Creatinina) ---
for dist, samples in final_samples.items():
    data = samples[:, idx_strong]
    ax2.hist(
        data,
        bins=50,
        density=True,
        histtype="step",
        label=f"{dist.capitalize()}",
        color=colors[dist],
        linewidth=2,
        linestyle=styles[dist],
    )

ax2.set_title(f"Distribución Posterior: Creatinina (Variable Fuerte)", fontsize=11)
ax2.set_xlabel("Valor del Peso (w)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()

# Guardar Plot
filename = f"distribution_comparison_final.png"
save_path = os.path.join(PLOTS_DIR, filename)
plt.savefig(save_path, dpi=300)
plt.close()
print(f"[PLOT] Gráfica guardada: {save_path}")

# =============================================================================
# 5. TABLA RESUMEN
# =============================================================================
df_results = pd.DataFrame(results_data)
# Pivotar para ver fácil la evolución con iteraciones
pivot_auc = df_results.pivot(index="Distribution", columns="Iterations", values="AUC")

print("\n--- RESUMEN FINAL (ROC-AUC) ---")
print(pivot_auc)

