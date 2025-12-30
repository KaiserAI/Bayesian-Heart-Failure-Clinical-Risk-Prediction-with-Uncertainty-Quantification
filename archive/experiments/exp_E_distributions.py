import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- IMPORTS DE CORE ---
from core.utils import load_data, calculate_metrics
from core.hybrid_model import HybridLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")
EXPERIMENT_NAME = "exp_E_threshold_tuning"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Resultados: {PLOTS_DIR}")

# =============================================================================
# 2. PREPARACIÓN (Modelo Híbrido Ganador)
# =============================================================================
print("\n--- ENTRENANDO MODELO HÍBRIDO ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train = np.hstack([np.ones((X_train_raw.shape[0], 1)), (X_train_raw - mean) / std])
X_test = np.hstack([np.ones((X_test_raw.shape[0], 1)), (X_test_raw - mean) / std])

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

model = HybridLogisticRegression(
    iterations=50000, proposal_width=0.05, prior_config=prior_config
)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)

# =============================================================================
# 3. BARRIDO DE UMBRALES
# =============================================================================
thresholds = np.arange(0.05, 0.95, 0.01)  # Pasos muy finos (0.01) para mayor precisión
results = []

print("\n--- CALCULANDO CURVAS ---")
for t in thresholds:
    preds_t = (probs >= t).astype(int)
    m = calculate_metrics(y_test, preds_t, probs)

    p = m["precision"]
    r = m["recall"]

    # F2-Score (Beta=2)
    beta = 2
    if (p + r) > 0:
        f2 = (1 + beta**2) * (p * r) / ((beta**2 * p) + r)
    else:
        f2 = 0.0

    results.append({"Threshold": t, "Precision": p, "Recall": r, "F2-Score": f2})

df = pd.DataFrame(results)

# =============================================================================
# 4. ANÁLISIS DE PUNTOS CLAVE
# =============================================================================

# A. Punto de Equilibrio (Balance)
idx_balance = abs(df["Precision"] - df["Recall"]).idxmin()
t_balance = df.loc[idx_balance, "Threshold"]

# B. Punto Óptimo Médico (Máx F2)
idx_f2 = df["F2-Score"].idxmax()
t_f2 = df.loc[idx_f2, "Threshold"]

# C. Rango y Punto Medio
t_min = min(t_balance, t_f2)
t_max = max(t_balance, t_f2)
t_mid_ideal = (t_min + t_max) / 2

# Buscar el umbral real más cercano al punto medio ideal
idx_mid = (np.abs(df["Threshold"] - t_mid_ideal)).argmin()
t_mid = df.loc[idx_mid, "Threshold"]

# =============================================================================
# 5. VISUALIZACIÓN
# =============================================================================
plt.figure(figsize=(12, 7))

# Curvas
plt.plot(
    df["Threshold"],
    df["Precision"],
    color="green",
    linestyle=":",
    label="Precision",
    alpha=0.6,
)
plt.plot(
    df["Threshold"], df["Recall"], color="red", linestyle=":", label="Recall", alpha=0.6
)
plt.plot(
    df["Threshold"], df["F2-Score"], color="black", linewidth=2.5, label="F2-Score"
)

# Zona de Decisión
plt.axvspan(t_min, t_max, color="gold", alpha=0.2, label="Zona de Decisión Clínica")

# Marcadores
# 1. Máx F2
plt.scatter(
    t_f2, df.loc[idx_f2, "F2-Score"], color="gold", s=150, edgecolors="black", zorder=5
)
plt.annotate(
    f"Máx F2\n({t_f2:.2f})",
    (t_f2, df.loc[idx_f2, "F2-Score"] + 0.02),
    ha="center",
    fontweight="bold",
)

# 2. Equilibrio
plt.scatter(
    t_balance,
    df.loc[idx_balance, "Recall"],
    color="gray",
    s=100,
    edgecolors="black",
    zorder=5,
    marker="X",
)
plt.annotate(
    f"Equilibrio\n({t_balance:.2f})",
    (t_balance, df.loc[idx_balance, "Recall"] - 0.05),
    ha="center",
    fontsize=9,
    color="gray",
)

# 3. Punto Medio (NUEVO)
plt.scatter(
    t_mid,
    df.loc[idx_mid, "F2-Score"],
    color="cyan",
    s=120,
    edgecolors="black",
    zorder=6,
    marker="D",
)
plt.annotate(
    f"Medio\n({t_mid:.2f})",
    (t_mid, df.loc[idx_mid, "F2-Score"] - 0.08),
    ha="center",
    fontweight="bold",
    color="teal",
)

plt.title("Elección del Umbral: El Sweet Spot Médico", fontsize=14)
plt.xlabel("Umbral de Probabilidad", fontsize=12)
plt.ylabel("Score (0-1)", fontsize=12)
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.tight_layout()

save_path = os.path.join(PLOTS_DIR, "threshold_sweetspot_detailed.png")
plt.savefig(save_path, dpi=300)
plt.close()

# =============================================================================
# 6. INFORME DE RESULTADOS
# =============================================================================
print(f"\n{'=' * 60}")
print(f"   ANÁLISIS DE LA ZONA DE DECISIÓN (SWEET SPOT)")
print(f"{'=' * 60}")

print(f"\n1. RANGO DE OPERACIÓN RECOMENDADO:")
print(f"   [{t_min:.2f}  <--------->  {t_max:.2f}]")
print(f"   (Agresivo)             (Conservador)")

print(f"\n2. DETALLE DE LOS TRES PUNTOS CLAVE:")

print(f"\n   A) OPCIÓN AGRESIVA (Máx F2 - Prioridad: Detectar Enfermos)")
print(f"      -> Umbral:    {t_f2:.2f}")
print(
    f"      -> Recall:    {df.loc[idx_f2, 'Recall'] * 100:.1f}%  (Detectas casi todo)"
)
print(
    f"      -> Precision: {df.loc[idx_f2, 'Precision'] * 100:.1f}%  (Mucho falso positivo)"
)

print(f"\n   B) OPCIÓN BALANCEADA (Punto Medio - El compromiso ideal)")
print(f"      -> Umbral:    {t_mid:.2f}")
print(f"      -> Recall:    {df.loc[idx_mid, 'Recall'] * 100:.1f}%")
print(f"      -> Precision: {df.loc[idx_mid, 'Precision'] * 100:.1f}%")
print(f"      -> F2-Score:  {df.loc[idx_mid, 'F2-Score']:.4f}")

print(f"\n   C) OPCIÓN CONSERVADORA (Equilibrio - Prioridad: No asustar)")
print(f"      -> Umbral:    {t_balance:.2f}")
print(f"      -> Recall:    {df.loc[idx_balance, 'Recall'] * 100:.1f}%")
print(f"      -> Precision: {df.loc[idx_balance, 'Precision'] * 100:.1f}%")

print(f"\n[PLOT] Gráfica detallada guardada en: {save_path}")
print(f"{'=' * 60}\n")
