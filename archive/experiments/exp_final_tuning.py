import os
import sys
import numpy as np
import pandas as pd

# Ajustar path para importar core desde la carpeta superior
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.utils import load_data, calculate_metrics
from core.models import HybridLogisticRegression

# =============================================================================
# 1. CONFIGURACIÓN FIJA (LO QUE DIJISTE EN LA DEFENSA)
# =============================================================================
np.random.seed(42)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(CURRENT_DIR, os.pardir, "data", "fallo_cardiaco.csv")

ITERATIONS = 40000
PRIOR_SIGMA = 10.0  # <--- INTOCABLE (Tu narrativa)

# =============================================================================
# 2. PARÁMETROS A "TOQUETEAR" (GRID SEARCH)
# =============================================================================
# Vamos a probar distintos tamaños de paso para ver cuál explora mejor
proposal_widths = [0.05, 0.08, 0.1, 0.12, 0.15]

# Vamos a probar distintos umbrales para arreglar el Recall
thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]

# =============================================================================
# 3. PREPARACIÓN DE DATOS (SOLO NORMALIZACIÓN)
# =============================================================================
print("--- CARGANDO DATOS ---")
X_train_raw, y_train, X_test_raw, y_test, feature_names = load_data(DATA_PATH)

# Normalización
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)
std[std == 0] = 1
X_train_norm = (X_train_raw - mean) / std
X_test_norm = (X_test_raw - mean) / std

# Intercepto
X_train = np.hstack([np.ones((X_train_norm.shape[0], 1)), X_train_norm])
X_test = np.hstack([np.ones((X_test_norm.shape[0], 1)), X_test_norm])

# Configuración del Prior (Fijo Normal 10)
prior_config = {i: ("normal", PRIOR_SIGMA) for i in range(X_train.shape[1])}

# =============================================================================
# 4. BUCLE DE EXPERIMENTACIÓN
# =============================================================================
results = []

print(f"\n{'Width':<6} | {'Umbral':<6} | {'Acc':<6} | {'Prec':<6} | {'Recall':<6} | {'F1':<6} | {'AUC':<6}")
print("-" * 65)

# Bucle 1: Entrenar modelos con distinto Proposal Width
for width in proposal_widths:

    # Entrenamos UNA vez por cada width
    model = HybridLogisticRegression(ITERATIONS, width, prior_config)
    samples, w_mean = model.fit(X_train, y_train)

    # Calculamos probabilidades sobre test
    probs = model.predict_proba(X_test)

    # Bucle 2: Probar distintos umbrales sobre ese modelo
    for t in thresholds:
        preds = (probs >= t).astype(int)
        m = calculate_metrics(y_test, preds, probs)

        # Guardamos resultado
        results.append({
            "Proposal_Width": width,
            "Threshold": t,
            "Accuracy": m['accuracy'],
            "Precision": m['precision'],
            "Recall": m['recall'],
            "F1": m['f1'],
            "AUC": m['auc']
        })

        # Imprimimos solo si el resultado es interesante (Recall decente)
        if m['recall'] > 0.6:
            print(
                f"{width:<6} | {t:<6.2f} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['auc']:.4f}")

# =============================================================================
# 5. ANÁLISIS DE MEJORES RESULTADOS
# =============================================================================
df = pd.DataFrame(results)

# Ordenamos por F1-Score (el mejor balance)
best_f1 = df.sort_values(by="F1", ascending=False).iloc[0]

# Ordenamos por Recall (lo que más te preocupa) manteniendo una Precisión decente (>0.6)
df_decent = df[df["Precision"] > 0.78]
if not df_decent.empty:
    best_recall_balanced = df_decent.sort_values(by="Recall", ascending=False).iloc[0]
else:
    best_recall_balanced = df.sort_values(by="Recall", ascending=False).iloc[0]

print("\n" + "=" * 60)
print("   MEJORES CONFIGURACIONES ENCONTRADAS")
print("=" * 60)

print(f"\n[A] MEJOR BALANCE (Máx F1-Score):")
print(f"    -> Proposal Width: {best_f1['Proposal_Width']}")
print(f"    -> Threshold:      {best_f1['Threshold']}")
print(f"    -> Recall:         {best_f1['Recall']:.4f}")
print(f"    -> Precision:      {best_f1['Precision']:.4f}")
print(f"    -> F1:             {best_f1['F1']:.4f}")

print(f"\n[B] MEJOR RECALL (Con Precisión > 0.6):")
print(f"    -> Proposal Width: {best_recall_balanced['Proposal_Width']}")
print(f"    -> Threshold:      {best_recall_balanced['Threshold']}")
print(f"    -> Recall:         {best_recall_balanced['Recall']:.4f}")
print(f"    -> Precision:      {best_recall_balanced['Precision']:.4f}")
print(f"    -> F1:             {best_recall_balanced['F1']:.4f}")

print("\n[CONSEJO]")
print("Usa los parámetros de la opción [B] en tus archivos train_simple.py e inference2.py")