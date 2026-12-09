"""Évalue séparément les modèles entraînés avec les features LBP + GLCM."""

import csv
from pathlib import Path

import joblib
import matplotlib

# L'évaluation produit des fichiers image sans ouvrir de fenêtre graphique.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_ROOT / "results" / "features"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_FILES = {
    "SVM": "svm_lbp_glcm.pkl",
    "Random Forest": "random_forest_lbp_glcm.pkl",
    "KNN": "knn_lbp_glcm.pkl",
}
CONFUSION_MATRIX_FILES = {
    "SVM": "confusion_matrix_svm_lbp_glcm.png",
    "Random Forest": "confusion_matrix_rf_lbp_glcm.png",
    "KNN": "confusion_matrix_knn_lbp_glcm.png",
}
METRIC_COLUMNS = ("Accuracy", "Precision", "Recall", "F1-score")


def _load_required(path: Path, loader):
    """Vérifie la présence d'un artefact puis le charge avec le loader fourni."""
    if not path.is_file():
        raise FileNotFoundError(f"Fichier requis introuvable : {path}")
    return loader(path)


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    output_path: Path,
) -> None:
    """Génère une matrice de confusion annotée avec matplotlib."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    figure_size = max(7, len(class_names) * 1.1)
    figure, axis = plt.subplots(figsize=(figure_size, figure_size * 0.82))
    heatmap = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(heatmap, ax=axis, fraction=0.046, pad=0.04)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        title=f"Matrice de confusion — {model_name} LBP + GLCM",
    )
    plt.setp(axis.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _save_comparison(metrics: list[dict[str, float | str]], output_path: Path) -> None:
    """Sauvegarde le graphique comparatif des scores des trois modèles."""
    model_names = [str(row["Model"]) for row in metrics]
    metric_positions = np.arange(len(METRIC_COLUMNS))
    bar_width = 0.24
    figure, axis = plt.subplots(figsize=(10, 6))

    for model_index, row in enumerate(metrics):
        scores = [float(row[column]) for column in METRIC_COLUMNS]
        offset = (model_index - (len(metrics) - 1) / 2) * bar_width
        bars = axis.bar(
            metric_positions + offset,
            scores,
            bar_width,
            label=model_names[model_index],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    axis.set_title("Comparaison des modèles — LBP + GLCM")
    axis.set_ylabel("Score")
    axis.set_xticks(metric_positions, METRIC_COLUMNS)
    axis.set_ylim(0, 1.12)
    axis.legend(title="Modèle")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_lbp_glcm(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> list[dict[str, float | str]]:
    """Évalue l'expérience fusionnée, sans utiliser les artefacts LBP seuls."""
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)
    figures_dir = Path(figures_dir)
    metrics_dir = Path(metrics_dir)

    X_test = _load_required(
        features_dir / "X_test_lbp_glcm.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    y_test = _load_required(
        features_dir / "y_test_lbp_glcm.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    class_names_array = _load_required(
        features_dir / "class_names.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    scaler = _load_required(models_dir / "scaler_lbp_glcm.pkl", joblib.load)

    if X_test.ndim != 2 or y_test.ndim != 1:
        raise ValueError("X_test_lbp_glcm doit être 2D et y_test_lbp_glcm doit être 1D.")
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError("X_test_lbp_glcm et y_test_lbp_glcm ont des tailles différentes.")
    if X_test.shape[0] == 0:
        raise ValueError("Le jeu de test LBP + GLCM est vide.")
    if not np.isfinite(X_test).all():
        raise ValueError("X_test_lbp_glcm contient des valeurs NaN ou infinies.")
    if class_names_array.ndim != 1 or class_names_array.size == 0:
        raise ValueError("class_names.npy doit contenir un vecteur non vide de classes.")

    class_names = [str(name) for name in class_names_array.tolist()]
    unknown_labels = sorted(set(map(str, y_test.tolist())) - set(class_names))
    if unknown_labels:
        raise ValueError(f"Labels de test absents de class_names.npy : {unknown_labels}")

    # Les fichiers de test sont bruts : appliquer le scaler ajusté pendant train.py.
    X_test_scaled = scaler.transform(X_test)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict[str, float | str]] = []
    for model_name, model_filename in MODEL_FILES.items():
        model = _load_required(models_dir / model_filename, joblib.load)
        y_pred = model.predict(X_test_scaled)
        row: dict[str, float | str] = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "F1-score": f1_score(y_test, y_pred, average="macro", zero_division=0),
        }
        metric_rows.append(row)
        _save_confusion_matrix(
            y_test,
            y_pred,
            class_names,
            model_name,
            figures_dir / CONFUSION_MATRIX_FILES[model_name],
        )

    csv_path = metrics_dir / "metrics_lbp_glcm.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("Model", *METRIC_COLUMNS))
        writer.writeheader()
        writer.writerows(metric_rows)

    _save_comparison(metric_rows, figures_dir / "comparison_lbp_glcm.png")

    # Tableau console concis avec quatre décimales.
    headers = ("Model", *METRIC_COLUMNS)
    widths = {}
    for header in headers:
        cell_widths = [
            len(str(row[header])) if header == "Model" else 9
            for row in metric_rows
        ]
        widths[header] = max(len(header), *cell_widths)
    print(" | ".join(header.ljust(widths[header]) for header in headers))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in metric_rows:
        cells = [str(row["Model"]).ljust(widths["Model"])]
        cells.extend(f"{float(row[column]):.4f}".ljust(widths[column]) for column in METRIC_COLUMNS)
        print(" | ".join(cells))
    print(f"Métriques : {csv_path.resolve()}")
    print(f"Visualisations : {figures_dir.resolve()}")

    return metric_rows


def main() -> None:
    """Lance l'évaluation LBP + GLCM avec les chemins standards du projet."""
    evaluate_lbp_glcm()


if __name__ == "__main__":
    main()
