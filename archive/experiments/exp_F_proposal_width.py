import os
import numpy as np
import matplotlib.pyplot as plt

# --- IMPORTS DE CORE ---
from core.utils import load_data
from core.hybrid_model import HybridLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")
EXPERIMENT_NAME = "exp_F_proposal_tuning"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Resultados: {PLOTS_DIR}")

# =============================================================================
# 2. PREPARACIÓN DE DATOS
# =============================================================================
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])

# Configuración híbrida ganadora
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

# =============================================================================
# 3. EXPERIMENTO DE WIDTHS
# =============================================================================
# Probamos rangos para buscar el ratio de aceptación ideal (23% - 50%)
widths = [0.01, 0.05, 0.1, 0.5, 2.0]
results = []
samples_dict = {}

print("\n--- INICIANDO TUNING DE PROPOSAL WIDTH ---")

for w in widths:
    print(f"Probando Width = {w}...", end=" ")

    # Menos iteraciones (10k) para que sea rápido, suficiente para ver el ratio
    model = HybridLogisticRegression(
        iterations=10000, proposal_width=w, prior_config=prior_config
    )
    samples, _, _ = model.fit(X_train, y_train)

    # CÁLCULO DEL RATIO DE ACEPTACIÓN
    # Contamos cuántas veces el valor cambió respecto al anterior
    changes = np.sum(np.abs(np.diff(samples, axis=0)).sum(axis=1) > 0)
    acceptance_rate = changes / len(samples)

    print(f"Aceptación: {acceptance_rate * 100:.2f}%")

    results.append({"Width": w, "Acceptance Rate": acceptance_rate})
    samples_dict[w] = samples

# =============================================================================
# 4. VISUALIZACIÓN DE TRAZAS
# =============================================================================
# Usamos Creatinina (idx 8+1=9) para ver si se mueve bien
idx_feat = 9

fig, axes = plt.subplots(len(widths), 1, figsize=(10, 12), sharex=True)

for i, w in enumerate(widths):
    ax = axes[i]
    rate = results[i]["Acceptance Rate"]

    # Plotear traza
    ax.plot(samples_dict[w][:, idx_feat], color="black", alpha=0.6, linewidth=0.8)

    # Semáforo de calidad
    if 0.23 <= rate <= 0.50:
        status = "IDEAL (Buen Mix)"
        color = "green"
    elif rate > 0.50:
        status = "MUY PEQUEÑO (Camina lento, alta correlación)"
        color = "orange"
    else:
        status = "MUY GRANDE (Mucho rechazo, se atasca)"
        color = "red"

    ax.set_title(
        f"Width: {w} | Aceptación: {rate * 100:.1f}% -> {status}",
        color=color,
        fontweight="bold",
    )
    ax.set_ylabel("Valor Peso")

axes[-1].set_xlabel("Iteraciones")
plt.tight_layout()

save_path = os.path.join(PLOTS_DIR, "proposal_tuning_trace.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"\n[PLOT] Gráfica guardada en: {save_path}")

