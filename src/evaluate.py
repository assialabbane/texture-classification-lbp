"""Évalue les modèles du dataset texture et génère les rapports associés."""

import csv
from pathlib import Path

import joblib
import matplotlib

# Les figures sont enregistrées sans ouvrir de fenêtre graphique.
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
    "SVM": "svm_texture.pkl",
    "Random Forest": "random_forest_texture.pkl",
    "KNN": "knn_texture.pkl",
}
CONFUSION_FILES = {
    "SVM": "confusion_matrix_svm.png",
    "Random Forest": "confusion_matrix_rf.png",
    "KNN": "confusion_matrix_knn.png",
}
METRIC_COLUMNS = ("Accuracy", "Precision", "Recall", "F1-score")


def _load_required(path: Path, loader):
    """Vérifie la présence d'un fichier avant de le charger."""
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
    """Crée et sauvegarde une matrice de confusion annotée."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    figure_size = max(6, len(class_names) * 1.2)
    figure, axis = plt.subplots(figsize=(figure_size, figure_size * 0.82))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        title=f"Matrice de confusion — {model_name}",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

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
    """Crée le graphique comparatif des métriques des modèles."""
    model_names = [str(row["Model"]) for row in metrics]
    positions = np.arange(len(METRIC_COLUMNS))
    bar_width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5.5))

    for index, row in enumerate(metrics):
        values = [float(row[column]) for column in METRIC_COLUMNS]
        offset = (index - (len(metrics) - 1) / 2) * bar_width
        bars = axis.bar(positions + offset, values, bar_width, label=model_names[index])
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    axis.set_title("Comparaison des modèles — Texture Classification")
    axis.set_ylabel("Score")
    axis.set_xticks(positions, METRIC_COLUMNS)
    axis.set_ylim(0, 1.12)
    axis.legend(title="Modèle")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_models(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> list[dict[str, float | str]]:
    """Évalue les trois modèles entraînés sur les features LBP + GLCM."""
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)
    figures_dir = Path(figures_dir)
    metrics_dir = Path(metrics_dir)

    X_test = _load_required(
        features_dir / "X_test_texture.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    y_test = _load_required(
        features_dir / "y_test_texture.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    class_names_array = _load_required(
        features_dir / "class_names.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    X_all = _load_required(
        features_dir / "X_lbp_glcm.npy",
        lambda path: np.load(path, allow_pickle=False),
    )
    scaler = _load_required(models_dir / "scaler_texture.pkl", joblib.load)

    if X_test.ndim != 2 or y_test.ndim != 1:
        raise ValueError("X_test_texture doit être 2D et y_test_texture doit être 1D.")
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError("Les features et labels du test n'ont pas la même taille.")
    if X_test.shape[0] == 0 or not np.isfinite(X_test).all():
        raise ValueError("Les features de test sont vides ou contiennent des valeurs non finies.")
    if X_all.ndim != 2 or X_test.shape[1] != X_all.shape[1]:
        raise ValueError("Les features de test ne correspondent pas à X_lbp_glcm.npy.")
    expected_test_rows = int(np.ceil(X_all.shape[0] * 0.2))
    if X_test.shape[0] != expected_test_rows:
        raise ValueError(
            "Les artefacts de test ne correspondent pas au dataset courant. "
            "Relancez python -m src.train avant l'évaluation."
        )
    if X_test.shape[1] != scaler.n_features_in_:
        raise ValueError("Le nombre de features est incompatible avec scaler_texture.pkl.")
    if class_names_array.ndim != 1 or class_names_array.size == 0:
        raise ValueError("class_names.npy doit contenir un vecteur de classes non vide.")

    class_names = [str(name) for name in class_names_array.tolist()]
    unknown_labels = sorted(set(map(str, y_test.tolist())) - set(class_names))
    if unknown_labels:
        raise ValueError(f"Labels de test absents de class_names.npy : {unknown_labels}")

    # Le scaler est celui ajusté sur le train, puis appliqué ici au test brut.
    X_test_scaled = scaler.transform(X_test)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | str]] = []
    for model_name, filename in MODEL_FILES.items():
        model = _load_required(models_dir / filename, joblib.load)
        model_classes = set(map(str, getattr(model, "classes_", [])))
        if model_classes != set(class_names):
            raise ValueError(
                f"{filename} ne correspond pas aux classes actuelles. "
                "Relancez python -m src.train."
            )
        predictions = model.predict(X_test_scaled)
        row: dict[str, float | str] = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, average="macro", zero_division=0),
            "Recall": recall_score(y_test, predictions, average="macro", zero_division=0),
            "F1-score": f1_score(y_test, predictions, average="macro", zero_division=0),
        }
        rows.append(row)
        _save_confusion_matrix(
            y_test,
            predictions,
            class_names,
            model_name,
            figures_dir / CONFUSION_FILES[model_name],
        )

    csv_path = metrics_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("Model", *METRIC_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    _save_comparison(rows, figures_dir / "model_comparison.png")
    _print_metrics_table(rows)
    print(f"Métriques enregistrées dans : {csv_path.resolve()}")
    print(f"Figures enregistrées dans : {figures_dir.resolve()}")
    return rows


def _print_metrics_table(rows: list[dict[str, float | str]]) -> None:
    """Affiche les scores dans un tableau aligné dans le terminal."""
    headers = ("Model", *METRIC_COLUMNS)
    widths = {}
    for header in headers:
        values = [len(str(row[header])) if header == "Model" else 9 for row in rows]
        widths[header] = max(len(header), *values)

    print(" | ".join(header.ljust(widths[header]) for header in headers))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in rows:
        cells = [str(row["Model"]).ljust(widths["Model"])]
        cells.extend(f"{float(row[name]):.4f}".ljust(widths[name]) for name in METRIC_COLUMNS)
        print(" | ".join(cells))


def main() -> None:
    """Lance l'évaluation avec les chemins standards du projet."""
    evaluate_models()


if __name__ == "__main__":
    main()
