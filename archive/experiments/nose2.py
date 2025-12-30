import os
import numpy as np
import matplotlib.pyplot as plt
from core.utils import load_data, calculate_metrics
from core.base_model import ProfLogisticRegression
from core.hybrid_model import HybridLogisticRegression

# Configuración
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")
ITERATIONS = 50000
WIDTH = 0.01

print("--- CARGANDO DATOS (NORMALIZADOS) ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std
X_train = np.hstack([np.ones((X_train_norm.shape[0], 1)), X_train_norm])
X_test = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

# =============================================================================
# DEFINIR LA "REALIDAD" DE LOS PRIORS (HÍBRIDO)
# =============================================================================
# Feature names (sin intercepto):
# ['age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 'ejection_fraction', 
#  'high_blood_pressure', 'platelets', 'serum_creatinine', 'serum_sodium', 'sex', 'smoking', 'time']

# Mapeo de índices (Recordar: w[0] es intercepto, w[1] es feature_names[0]...)
idx_map = {name: i+1 for i, name in enumerate(feature_names)}

hybrid_config = {}

# 1. INTERCEPTO: Siempre libre (Normal, Sigma 10)
hybrid_config[0] = ('normal', 10.0)

# 2. GRUPO "RUIDO" -> LAPLACE (Sigma muy bajo 0.1)
# Queremos eliminarlas agresivamente
ruido_vars = ['diabetes', 'sex', 'smoking', 'anaemia']
for v in ruido_vars:
    if v in idx_map:
        hybrid_config[idx_map[v]] = ('laplace', 0.1)

# 3. GRUPO "ROBUSTO" -> STUDENT-T (Sigma medio 1.0)
# Tienen valores extremos, necesitamos colas pesadas
robusto_vars = ['creatinine_phosphokinase', 'platelets', 'serum_creatinine']
for v in robusto_vars:
    if v in idx_map:
        hybrid_config[idx_map[v]] = ('student', 1.0)

# 4. GRUPO "ESTÁNDAR" -> NORMAL (Sigma 1.0 - 5.0)
# Resto de variables importantes
estandar_vars = ['age', 'ejection_fraction', 'serum_sodium', 'high_blood_pressure', 'time']
for v in estandar_vars:
    if v in idx_map:
        hybrid_config[idx_map[v]] = ('normal', 2.0)

print("\nCONFIGURACIÓN HÍBRIDA:")
for i in range(len(feature_names)+1):
    name = "Intercepto" if i==0 else feature_names[i-1]
    cfg = hybrid_config.get(i, ('normal', 1.0))
    print(f"  w[{i}] {name:<25} -> {cfg[0].upper()} (sigma={cfg[1]})")

# =============================================================================
# EJECUCIÓN
# =============================================================================

# MODELO A: SOLO LAPLACE (Tu campeón anterior)
print("\n[A] Entrenando GLOBAL LAPLACE (Benchmark)...")
model_a = ProfLogisticRegression(iterations=ITERATIONS, proposal_width=WIDTH, prior_type='laplace', prior_sigma=1.0)
samples_a, _, _ = model_a.fit(X_train, y_train)
metrics_a = calculate_metrics(y_test, model_a.predict(X_test), model_a.predict_proba(X_test))

# MODELO B: HÍBRIDO (Tu idea)
print("\n[B] Entrenando HÍBRIDO (Ajustado a la realidad)...")
model_b = HybridLogisticRegression(iterations=ITERATIONS, proposal_width=WIDTH, prior_config=hybrid_config)
samples_b, _, _ = model_b.fit(X_train, y_train)
metrics_b = calculate_metrics(y_test, model_b.predict(X_test), model_b.predict_proba(X_test))


# =============================================================================
# RESULTADOS
# =============================================================================
print("\n--- COMPARACIÓN DE RENDIMIENTO ---")
print(f"{'Métrica':<10} | {'[A] Global Laplace':<18} | {'[B] Híbrido (Tu idea)':<18}")
print("-" * 55)
print(f"{'Acc':<10} | {metrics_a['accuracy']:.4f}             | {metrics_b['accuracy']:.4f}")
print(f"{'AUC':<10} | {metrics_a['auc']:.4f}             | {metrics_b['auc']:.4f}")
print(f"{'F1':<10} | {metrics_a['f1']:.4f}             | {metrics_b['f1']:.4f}")

tn_a, fp_a, fn_a, tp_a = metrics_a['confusion_matrix']
tn_b, fp_b, fn_b, tp_b = metrics_b['confusion_matrix']
print(f"{'Falsos Neg':<10} | {fn_a:<18} | {fn_b:<18}")


# =============================================================================
# VISUALIZACIÓN: EFECTO EN LOS PESOS
# =============================================================================
# Vamos a ver si el híbrido logró "matar" mejor a la diabetes y "respetar" a la creatinina
idx_diabetes = idx_map['diabetes']
idx_creat = idx_map['serum_creatinine']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Diabetes (Esperamos pico extremo en el híbrido)
ax1.hist(samples_a[5000:, idx_diabetes], bins=50, density=True, histtype='step', color='red', label='Global Laplace', linewidth=2)
ax1.hist(samples_b[5000:, idx_diabetes], bins=50, density=True, histtype='step', color='blue', label='Híbrido (Laplace 0.1)', linewidth=2)
ax1.set_title("Efecto en RUIDO (Diabetes)")
ax1.legend()
ax1.set_xlim(-1, 1)

# Creatinina (Esperamos colas más anchas en el híbrido por Student-t)
ax2.hist(samples_a[5000:, idx_creat], bins=50, density=True, histtype='step', color='red', label='Global Laplace', linewidth=2)
ax2.hist(samples_b[5000:, idx_creat], bins=50, density=True, histtype='step', color='green', label='Híbrido (Student)', linewidth=2)
ax2.set_title("Efecto en BIOMARCADOR (Creatinina)")
ax2.legend()

plt.suptitle("Impacto de los Priors Híbridos en la Posterior", fontsize=16)
plt.show()