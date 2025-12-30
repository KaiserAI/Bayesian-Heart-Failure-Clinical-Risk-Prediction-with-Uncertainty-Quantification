import os
import numpy as np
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
EXPERIMENT_NAME = "exp_H_pca"
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots", EXPERIMENT_NAME)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"--- CONFIGURACIÓN ---")
print(f"[INFO] Resultados: {PLOTS_DIR}")


# =============================================================================
# 2. IMPLEMENTACIÓN MANUAL DE PCA (SIN SKLEARN)
# =============================================================================
def manual_pca(X_train, X_test, n_components):
    """
    Realiza PCA usando Descomposición en Valores Singulares (SVD).
    Asume que X ya está normalizado (media 0).
    """
    # 1. Matriz de Covarianza (X.T @ X) / (n-1)
    # Nota: Usamos SVD directamente sobre X para mayor estabilidad numérica
    # U, S, Vt = svd(X) -> X = U * S * Vt
    # Los componentes principales están en Vt (filas)

    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)

    # 2. Seleccionar los Top K componentes (transponemos Vt para tener columnas)
    components = Vt.T[:, :n_components]

    # 3. Proyectar los datos (Transformación)
    X_train_pca = np.dot(X_train, components)
    X_test_pca = np.dot(X_test, components)

    # 4. Calcular Varianza Explicada (para info)
    explained_variance = (S**2) / (len(X_train) - 1)
    total_var = explained_variance.sum()
    explained_ratio = explained_variance[:n_components].sum() / total_var

    return X_train_pca, X_test_pca, explained_ratio


# =============================================================================
# 3. PREPARACIÓN DE DATOS
# =============================================================================
print("\n--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización OBLIGATORIA para PCA
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1

X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# Tenemos 12 features originales + 1 intercepto (que añadiremos después)
n_features_total = X_train_norm.shape[1]
print(f"Features originales: {n_features_total}")

# =============================================================================
# 4. EXPERIMENTO: BARRIDO DE DIMENSIONES
# =============================================================================
# Probaremos 3 niveles de reducción:
# - 3 componentes (Muy agresivo, solo lo esencial)
# - 6 componentes (Medio, mitad de datos)
# - 9 componentes (Suave, casi toda la info)
dimensions = [3, 6, 9]

results = []
metrics_cache = {}

print("\n--- INICIANDO PCA ---")
print(f"{'Dim':<5} | {'Var Explicada':<15} | {'Acc':<8} | {'AUC':<8} | {'Recall':<8}")
print("-" * 60)

for n_comp in dimensions:
    # 1. Aplicar PCA
    X_train_pca, X_test_pca, var_ratio = manual_pca(X_train_norm, X_test_norm, n_comp)

    # 2. Añadir Intercepto (Siempre después de transformar)
    X_train_final = np.hstack([np.ones((X_train_pca.shape[0], 1)), X_train_pca])
    X_test_final = np.hstack([np.ones((X_test_pca.shape[0], 1)), X_test_pca])

    # 3. Configurar Priors Genéricos
    # Como PCA mezcla las variables, ya no sabemos qué es "Diabetes" o "Edad".
    # Usamos un Prior Normal(10.0) para todo (libre pero regularizado).
    # Indices: 0 es intercepto, 1 a n_comp son los componentes.
    prior_config = {i: ("normal", 10.0) for i in range(n_comp + 1)}

    # 4. Entrenar Modelo
    model = HybridLogisticRegression(
        iterations=20000,
        proposal_width=0.1,  # Usamos el width optimizado 0.1
        prior_config=prior_config,
    )
    model.fit(X_train_final, y_train)

    # 5. Evaluar
    probs = model.predict_proba(X_test_final)
    # Usamos el umbral estándar 0.5 para comparar poder bruto,
    # o el 0.12 si queremos ver su capacidad de screening. Usemos 0.5 por neutralidad ahora.
    preds = (probs >= 0.5).astype(int)

    m = calculate_metrics(y_test, preds, probs)

    print(
        f"{n_comp:<5} | {var_ratio * 100:.1f}%          | {m['accuracy']:.4f}   | {m['auc']:.4f}   | {m['recall']:.4f}"
    )

    results.append(
        {
            "Components": n_comp,
            "Explained Variance": var_ratio,
            "Accuracy": m["accuracy"],
            "AUC": m["auc"],
            "F1": m["f1"],
        }
    )

    # Guardamos para plotear ROC si quisieras
    metrics_cache[n_comp] = m

# =============================================================================
# 5. VISUALIZACIÓN
# =============================================================================
# Comparativa de AUC vs Dimensiones
dims = [r["Components"] for r in results]
aucs = [r["AUC"] for r in results]
vars_ = [r["Explained Variance"] for r in results]

fig, ax1 = plt.subplots(figsize=(10, 6))

color = "tab:blue"
ax1.set_xlabel("Número de Componentes (PCA)")
ax1.set_ylabel("ROC-AUC", color=color, fontweight="bold")
ax1.plot(dims, aucs, color=color, marker="o", linewidth=2, label="AUC del Modelo")
ax1.tick_params(axis="y", labelcolor=color)
ax1.set_ylim(0.5, 0.9)  # Escala fija para ver diferencias reales

ax2 = ax1.twinx()  # Segundo eje para la varianza
color = "tab:gray"
ax2.set_ylabel("Varianza Explicada Acumulada", color=color, fontweight="bold")
ax2.plot(
    dims, vars_, color=color, linestyle="--", marker="x", label="Varianza Explicada"
)
ax2.tick_params(axis="y", labelcolor=color)
ax2.set_ylim(0, 1.1)

plt.title("Efecto de la Reducción de Dimensionalidad (PCA) en el Modelo")
fig.tight_layout()

save_path = os.path.join(PLOTS_DIR, "pca_impact.png")
plt.savefig(save_path, dpi=300)
plt.close()

print(f"\n[PLOT] Gráfica guardada en: {save_path}")

# =============================================================================
# 6. CONCLUSIÓN AUTOMÁTICA
# =============================================================================
best_res = max(results, key=lambda x: x["AUC"])
print(f"\n[CONCLUSIÓN]")
print(
    f"Mejor configuración: {best_res['Components']} Componentes (AUC {best_res['AUC']:.4f})"
)
print(f"Comparado con tu Modelo Híbrido Completo (AUC ~0.84)...")
if best_res["AUC"] > 0.84:
    print(" -> ¡PCA MEJORÓ el modelo! Has eliminado ruido exitosamente.")
else:
    print(" -> PCA NO superó al modelo original.")
    print(
        "    Razón probable: La pérdida del Prior Informado (Médico) pesa más que la reducción de ruido."
    )

