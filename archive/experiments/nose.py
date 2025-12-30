import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from core.utils import load_data, calculate_metrics
from core.base_model import ProfLogisticRegression

# Configuración
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

print("--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Identificamos columnas numéricas (excluyendo binarias 0/1)
# Basado en tu EDA anterior
numerical_cols_indices = [
    feature_names.index('age'),
    feature_names.index('creatinine_phosphokinase'),
    feature_names.index('ejection_fraction'),
    feature_names.index('platelets'),
    feature_names.index('serum_creatinine'),
    feature_names.index('serum_sodium')
    # Excluimos 'time' pq ya sabemos que la quitaremos
]
numerical_names = [feature_names[i] for i in numerical_cols_indices]

# =============================================================================
# 1. ANÁLISIS DE DISTRIBUCIONES (HISTOGRAMA + Q-Q PLOT)
# =============================================================================
print("\n[1] ANALIZANDO DISTRIBUCIONES ORIGINALES...")


def analyze_distributions(X, feature_names, indices):
    n_cols = 3  # 3 pares de gráficos por fila
    n_rows = len(indices)

    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))

    candidates_for_log = []

    for i, idx in enumerate(indices):
        data = X[:, idx]
        col_name = feature_names[idx]

        # Histograma (Izquierda)
        ax_hist = axes[i, 0]
        ax_hist.hist(data, bins=30, density=True, color='skyblue', alpha=0.7)
        # Ajuste Normal teórico
        mu, std = stats.norm.fit(data)
        x_p = np.linspace(data.min(), data.max(), 100)
        p = stats.norm.pdf(x_p, mu, std)
        ax_hist.plot(x_p, p, 'k', linewidth=2, label='Normal Teórica')
        ax_hist.set_title(f'Histograma: {col_name}')
        ax_hist.legend()

        # Q-Q Plot (Derecha)
        ax_qq = axes[i, 1]
        stats.probplot(data, dist="norm", plot=ax_qq)
        ax_qq.set_title(f'Q-Q Plot: {col_name}')

        # Test de Skewness (Sesgo)
        # Si skew > 1, está muy sesgada a la derecha -> Candidata a Log
        skewness = stats.skew(data)
        ax_hist.text(0.95, 0.8, f"Skew: {skewness:.2f}", transform=ax_hist.transAxes, ha='right')

        if abs(skewness) > 0.75:
            candidates_for_log.append(idx)

    plt.tight_layout()
    plt.show()
    return candidates_for_log


log_indices = analyze_distributions(X_train_raw, feature_names, numerical_cols_indices)
log_names = [feature_names[i] for i in log_indices]

print(f"\nVARIABLES QUE NECESITAN TRANSFORMACIÓN (SKEW > 0.75):")
print(f"-> {log_names}")
print("Explicación: Estas variables no son normales. Aplicaremos Logaritmo para 'ajustarlas'.")


# =============================================================================
# 2. TRANSFORMACIÓN INTELIGENTE
# =============================================================================

def smart_preprocess(X_raw, indices_to_log):
    X_new = X_raw.copy()

    # 1. Aplicar Logaritmo a las variables sesgadas
    # Usamos log1p (log(1+x)) para evitar log(0) si hay ceros
    for idx in indices_to_log:
        X_new[:, idx] = np.log1p(X_new[:, idx])

    # 2. Normalización Estándar (Z-Score) A TODOS
    # (Ahora las Log-variables se verán como campanas de Gauss)
    mean = np.mean(X_new, axis=0)
    std = np.std(X_new, axis=0)
    std[std == 0] = 1

    X_scaled = (X_new - mean) / std

    # 3. Intercepto
    return np.hstack([np.ones((X_scaled.shape[0], 1)), X_scaled])


# Preparamos dos sets de datos para comparar
# A: Solo Estandarizado (Lo que hacíamos antes)
X_train_A = smart_preprocess(X_train_raw, [])  # Lista vacía = no log
X_test_A = smart_preprocess(X_test_raw, [])

# B: Transformado (Log + Estandarizado)
X_train_B = smart_preprocess(X_train_raw, log_indices)
X_test_B = smart_preprocess(X_test_raw, log_indices)

# =============================================================================
# 3. EL DUELO DE MODELOS
# =============================================================================
ITERATIONS = 40000  # Un poco menos para ir rápido
WIDTH = 0.1
PRIOR = 'laplace'

print("\n" + "=" * 50)
print(" EXPERIMENTO: ¿AYUDA AJUSTAR LA DISTRIBUCIÓN DE LOS DATOS?")
print("=" * 50)

# MODELO A (BASELINE)
print("\n[A] Entrenando con Datos Estándar (Sin Log)...")
model_a = ProfLogisticRegression(iterations=ITERATIONS, proposal_width=WIDTH, prior_type=PRIOR)
model_a.fit(X_train_A, y_train)
metrics_a = calculate_metrics(y_test, model_a.predict(X_test_A), model_a.predict_proba(X_test_A))

# MODELO B (TRANSFORMADO)
print(f"\n[B] Entrenando con Datos Transformados (Log en {len(log_names)} vars)...")
model_b = ProfLogisticRegression(iterations=ITERATIONS, proposal_width=WIDTH, prior_type=PRIOR)
model_b.fit(X_train_B, y_train)
metrics_b = calculate_metrics(y_test, model_b.predict(X_test_B), model_b.predict_proba(X_test_B))

# RESULTADOS
print("\n--- COMPARACIÓN DE RESULTADOS ---")
print(f"{'Métrica':<10} | {'[A] Estándar':<15} | {'[B] Ajustado (Log)':<15}")
print("-" * 50)
print(f"{'Acc':<10} | {metrics_a['accuracy']:.4f}          | {metrics_b['accuracy']:.4f}")
print(f"{'AUC':<10} | {metrics_a['auc']:.4f}          | {metrics_b['auc']:.4f}")
print(f"{'F1':<10} | {metrics_a['f1']:.4f}          | {metrics_b['f1']:.4f}")

# VISUALIZACIÓN DEL EFECTO EN LOS DATOS
# Vamos a ver cómo cambió la 'Creatinine Phosphokinase' (que suele ser muy sesgada)
idx_cpk = feature_names.index('creatinine_phosphokinase')

plt.figure(figsize=(12, 5))

# Antes (Standard Scaler simple)
plt.subplot(1, 2, 1)
data_a = X_train_A[:, idx_cpk + 1]  # +1 por intercepto
plt.hist(data_a, bins=30, color='gray', alpha=0.7)
plt.title(f"Antes (Solo Scaler)\nSkew={stats.skew(data_a):.2f}")
plt.xlabel("Valor Estandarizado")

# Después (Log + Scaler)
plt.subplot(1, 2, 2)
data_b = X_train_B[:, idx_cpk + 1]
plt.hist(data_b, bins=30, color='green', alpha=0.7)
plt.title(f"Después (Log + Scaler)\nSkew={stats.skew(data_b):.2f}")
plt.xlabel("Valor Transformado")
plt.suptitle(f"Efecto de la Transformación en CPK", fontsize=14)

plt.show()
