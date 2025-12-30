import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_data(filepath, test_size=0.1):
    """Carga y divide los datos usando solo Pandas."""
    data = pd.read_csv(filepath)
    # Mezclar y dividir
    data_test = data.sample(frac=test_size, random_state=42)
    data_train = data.drop(data_test.index)

    # Separar X e y
    X_train = data_train.iloc[:, :-1].values
    y_train = data_train.iloc[:, -1].values
    X_test = data_test.iloc[:, :-1].values
    y_test = data_test.iloc[:, -1].values

    feature_names = data.columns[:-1].tolist()

    return X_train, y_train, X_test, y_test, feature_names


def calculate_metrics(y_true, y_pred, y_prob):
    """Calcula métricas manualmente sin sklearn."""
    # Matriz de Confusión
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    # Métricas básicas
    accuracy = (TP + TN) / len(y_true)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # Cálculo manual de AUC (Regla del trapecio)
    # Ordenar por probabilidad descendente
    desc_idx = np.argsort(y_prob)[::-1]
    y_true_sorted = y_true[desc_idx]

    # Calcular TPR y FPR acumulados
    P_total = np.sum(y_true == 1)
    N_total = np.sum(y_true == 0)

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    tpr = np.insert(tps / P_total, 0, 0)
    fpr = np.insert(fps / N_total, 0, 0)

    auc_score = np.trapz(tpr, fpr)

    return {
        "confusion_matrix": (TN, FP, FN, TP),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc_score,
        "fpr": fpr,
        "tpr": tpr
    }


def print_detailed_metrics(title, metrics):
    """Imprime las métricas con la explicación pedagógica."""
    TN, FP, FN, TP = metrics["confusion_matrix"]

    print(f"\n{'=' * 60}")
    print(f"   RESULTADOS EXPERIMENTO: {title}")
    print(f"{'=' * 60}")

    print(f"\n[1] MATRIZ DE CONFUSIÓN:")
    print(f"    Verdaderos Negativos (TN): {TN} (Sanos detectados correctamente)")
    print(f"    Falsos Positivos     (FP): {FP} (Sanos confundidos con enfermos)")
    print(f"    Falsos Negativos     (FN): {FN} (Enfermos no detectados - ¡Peligroso!)")
    print(f"    Verdaderos Positivos (TP): {TP} (Enfermos detectados correctamente)")

    print(f"\n[2] MÉTRICAS CLAVE:")
    print(f"    Accuracy:  {metrics['accuracy']:.4f} (¿Qué porcentaje total acerté?)")
    print(f"    Precision: {metrics['precision']:.4f} (De los que dije que eran Fallo, ¿cuántos lo eran?)")
    print(f"    Recall:    {metrics['recall']:.4f} (De los que realmente tenían Fallo, ¿a cuántos pillé?)")
    print(f"    F1-Score:  {metrics['f1']:.4f} (Balance entre Precision y Recall)")
    print(f"    ROC-AUC:   {metrics['auc']:.4f} (Capacidad de distinción global del modelo)")


def plot_distributions(samples, w_mean, w_std, feature_names, title):
    """Dibuja los histogramas de los pesos."""
    n_params = samples.shape[1]
    n_cols = 4
    n_rows = int(np.ceil(n_params / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3 * n_rows))
    fig.suptitle(f"Distribuciones Posteriores - {title}", fontsize=16)
    axes = axes.flatten()

    from scipy.stats import norm

    for i in range(n_params):
        # Histograma
        axes[i].hist(samples[:, i], bins=30, density=True, color='skyblue', alpha=0.7)

        # Curva normal si hay varianza
        if w_std[i] > 1e-6:
            x_vals = np.linspace(w_mean[i] - 3 * w_std[i], w_mean[i] + 3 * w_std[i], 100)
            axes[i].plot(x_vals, norm.pdf(x_vals, w_mean[i], w_std[i]), 'r-')

        name = "Intercepto" if i == 0 else feature_names[i - 1]
        axes[i].set_title(f'w[{i}]: {name}', fontsize=9)

    # Limpiar ejes vacíos
    for j in range(n_params, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()
