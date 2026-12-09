"""Évalue le SVM LBP + GLCM sur des images rangées par classe externe."""

import csv
import sys
import warnings
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

matplotlib.use("Agg")  # Génère le PNG sans dépendre d'une fenêtre Tcl/Tk.
import matplotlib.pyplot as plt

from src.glcm_features import extract_glcm_features
from src.lbp_features import extract_lbp_features
from src.preprocessing import load_image, preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DATASET_DIR = PROJECT_ROOT / "dataset" / "external_test"
MODELS_DIR = PROJECT_ROOT / "models"
CLASS_NAMES_PATH = PROJECT_ROOT / "results" / "features" / "class_names.npy"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_FEATURE_COUNT = 74
KTH_TIPS2B_FILENAME_PREFIX = "kth_tips2b_"


def collect_external_features(
    dataset_dir: Path,
    class_names: list[str],
) -> tuple[np.ndarray, list[str], list[str]]:
    """Charge et transforme les images externes en vecteurs LBP + GLCM.

    Les dossiers immédiats définissent les vraies étiquettes. Les fichiers
    illisibles sont signalés et ignorés; les extensions non autorisées le sont
    également.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dossier d'évaluation externe introuvable : {dataset_dir}")

    all_directories = sorted(
        (path for path in dataset_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    )
    class_directories = [path for path in all_directories if path.name in class_names]
    ignored_directories = [path for path in all_directories if path.name not in class_names]
    for directory in ignored_directories:
        print(f"Dossier ignoré (nom non présent dans class_names.npy) : {directory.name}")

    detected_classes = [path.name for path in class_directories]
    if not detected_classes:
        raise ValueError(
            f"Aucun dossier correspondant aux classes du modèle trouvé dans {dataset_dir}."
        )

    # Quand un lot nommé KTH-TIPS2-b est présent, n'évaluer que ce lot tagué.
    # Cela garde les anciennes images de démonstration intactes sans les mélanger.
    has_kth_tips2b_batch = any(
        path.is_file()
        and path.suffix.lower() in ALLOWED_EXTENSIONS
        and path.name.lower().startswith(KTH_TIPS2B_FILENAME_PREFIX)
        for class_directory in class_directories
        for path in class_directory.rglob("*")
    )
    if has_kth_tips2b_batch:
        print("Lot KTH-TIPS2-b détecté : seules les images taguées KTH-TIPS2-b seront évaluées.")

    feature_rows: list[np.ndarray] = []
    true_labels: list[str] = []
    image_names: list[str] = []

    for class_directory in class_directories:
        image_paths = sorted(
            (
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
            ),
            key=lambda path: str(path).lower(),
        )
        if has_kth_tips2b_batch:
            image_paths = [
                path
                for path in image_paths
                if path.name.lower().startswith(KTH_TIPS2B_FILENAME_PREFIX)
            ]
            if not image_paths:
                continue
        ignored_files = [
            path
            for path in class_directory.rglob("*")
            if path.is_file() and path.suffix.lower() not in ALLOWED_EXTENSIONS
        ]
        for path in ignored_files:
            warnings.warn(
                f"Extension ignorée (JPG/JPEG/PNG uniquement) : {path}",
                stacklevel=2,
            )

        for image_path in image_paths:
            try:
                rgb_image = load_image(image_path)
                grayscale = preprocess_image(rgb_image)
                lbp_vector = extract_lbp_features(grayscale, radius=3, points=24)
                glcm_vector = extract_glcm_features(grayscale)
                combined_vector = np.concatenate((lbp_vector, glcm_vector))
                if combined_vector.size != EXPECTED_FEATURE_COUNT:
                    raise ValueError(
                        f"{image_path.name} produit {combined_vector.size} features, "
                        f"au lieu de {EXPECTED_FEATURE_COUNT}."
                    )
                feature_rows.append(combined_vector)
                true_labels.append(class_directory.name)
                image_names.append(image_path.name)
            except (OSError, ValueError, cv2.error) as error:
                warnings.warn(f"Image ignorée ({image_path}) : {error}", stacklevel=2)

    if not feature_rows:
        raise ValueError(
            f"Aucune image JPG/JPEG/PNG lisible trouvée dans {dataset_dir}."
        )

    return np.vstack(feature_rows), true_labels, image_names


def save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Crée et sauvegarde la matrice de confusion avec l'ordre des classes fixé."""
    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Classe prédite",
        ylabel="Classe réelle",
        title="Matrice de confusion — Évaluation externe SVM LBP + GLCM",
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def evaluate_external(
    dataset_dir: Path = EXTERNAL_DATASET_DIR,
    models_dir: Path = MODELS_DIR,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> None:
    """Évalue le SVM sauvegardé, écrit les résultats et affiche les métriques."""
    model_path = Path(models_dir) / "svm_texture.pkl"
    scaler_path = Path(models_dir) / "scaler_texture.pkl"
    required_paths = (model_path, scaler_path, Path(class_names_path))
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError("Fichiers requis introuvables : " + ", ".join(missing_paths))

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    loaded_class_names = np.load(class_names_path, allow_pickle=False)
    if loaded_class_names.ndim != 1 or loaded_class_names.size == 0:
        raise ValueError("class_names.npy doit contenir un vecteur de classes non vide.")
    class_names = [str(name) for name in loaded_class_names.tolist()]

    model_classes = [str(name) for name in model.classes_]
    if model_classes != class_names:
        raise ValueError(
            "L'ordre des classes du SVM ne correspond pas à class_names.npy. "
            f"SVM : {model_classes}; class_names.npy : {class_names}."
        )
    if getattr(scaler, "n_features_in_", None) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            "Le scaler n'attend pas 74 features : "
            f"{getattr(scaler, 'n_features_in_', 'inconnu')} reçues."
        )
    if getattr(model, "n_features_in_", None) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            "Le SVM n'attend pas 74 features : "
            f"{getattr(model, 'n_features_in_', 'inconnu')} reçues."
        )
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Le SVM sauvegardé ne fournit pas predict_proba().")

    X_external, y_true, image_names = collect_external_features(
        Path(dataset_dir), class_names
    )
    if X_external.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Les images produisent {X_external.shape[1]} features, "
            f"au lieu de {EXPECTED_FEATURE_COUNT}."
        )

    X_scaled = scaler.transform(X_external)
    y_pred = [str(label) for label in model.predict(X_scaled)]
    probabilities = model.predict_proba(X_scaled)
    model_class_indices = {name: index for index, name in enumerate(model_classes)}
    confidences = [
        float(probabilities[row, model_class_indices[prediction]] * 100)
        for row, prediction in enumerate(y_pred)
    ]
    correct_flags = [truth == prediction for truth, prediction in zip(y_true, y_pred)]

    print("\nRésultats par image :")
    print(f"{'Image':<28} {'True class':<24} {'Prediction':<24} {'Confidence':>12}  ✓/✗")
    print("-" * 96)
    for name, truth, prediction, confidence, correct in zip(
        image_names, y_true, y_pred, confidences, correct_flags
    ):
        symbol = "✓" if correct else "✗"
        print(f"{name:<28} {truth:<24} {prediction:<24} {confidence:>10.2f}%  {symbol}")

    accuracy = accuracy_score(y_true, y_pred)
    correct_count = sum(correct_flags)
    incorrect_count = len(correct_flags) - correct_count
    print(f"\nNombre total d'images : {len(y_true)}")
    print(f"Nombre correct : {correct_count}")
    print(f"Nombre incorrect : {incorrect_count}")
    print(f"Accuracy externe : {accuracy * 100:.2f} %")
    print("\nClassification report :")
    evaluated_classes = [name for name in class_names if name in set(y_true)]
    print(
        classification_report(
            y_true,
            y_pred,
            labels=evaluated_classes,
            target_names=evaluated_classes,
            zero_division=0,
        )
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = METRICS_DIR / "external_test_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image", "true_class", "prediction", "confidence_percent", "correct"])
        for row in zip(image_names, y_true, y_pred, confidences, correct_flags):
            writer.writerow([*row[:4], row[4]])

    figure_path = FIGURES_DIR / "confusion_matrix_external.png"
    save_confusion_matrix(y_true, y_pred, class_names, figure_path)
    print(f"CSV enregistré : {csv_path.resolve()}")
    print(f"Matrice de confusion enregistrée : {figure_path.resolve()}")
    print("Evaluation externe terminée.")


def main() -> None:
    """Point d'entrée standard : python -m src.test_external."""
    # Les symboles ✓/✗ ne sont pas représentables dans l'encodage cp1252 par défaut.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    evaluate_external()


if __name__ == "__main__":
    main()
