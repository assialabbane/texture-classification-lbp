"""Évalue les modèles sur des échantillons physiques absents de l'entraînement.

Validation croisée à quatre plis : chaque pli réserve un échantillon (a, b, c
ou d) pour le test. Contrairement au découpage aléatoire, deux photos du même
morceau d'aluminium, de liège ou de coton ne sont jamais réparties entre
l'entraînement et le test.
"""

import csv

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import FEATURES_DIR, FIGURES_DIR, METRICS_DIR, _save_confusion_matrix
from src.sample_groups import SAMPLE_NAMES
from src.train import build_models


LBP_FEATURE_COUNT = 26


def evaluate_by_sample() -> list[dict[str, float | str]]:
    """Calcule les scores par pli et enregistre le CSV et la matrice du SVM."""
    X = np.load(FEATURES_DIR / "X_lbp_glcm.npy", allow_pickle=False)
    y = np.load(FEATURES_DIR / "y.npy", allow_pickle=False)
    samples = np.load(FEATURES_DIR / "samples.npy", allow_pickle=False)
    class_names = np.load(FEATURES_DIR / "class_names.npy", allow_pickle=False).tolist()
    if not len(X) == len(y) == len(samples):
        raise ValueError("Features désynchronisées : relancez src.create_features_dataset.")

    rows: list[dict[str, float | str]] = []
    for feature_name, matrix in (("LBP", X[:, :LBP_FEATURE_COUNT]), ("LBP + GLCM", X)):
        for model_name in build_models():
            predictions = np.empty_like(y)
            row: dict[str, float | str] = {"Features": feature_name, "Model": model_name}
            for sample in SAMPLE_NAMES:
                test = samples == sample
                pipeline = make_pipeline(StandardScaler(), build_models()[model_name])
                pipeline.fit(matrix[~test], y[~test])
                predictions[test] = pipeline.predict(matrix[test])
                row[f"Sample {sample}"] = accuracy_score(y[test], predictions[test])
            row["Accuracy"] = accuracy_score(y, predictions)
            row["Macro F1"] = f1_score(y, predictions, average="macro")
            rows.append(row)
            folds = " ".join(f"{row[f'Sample {name}'] * 100:6.2f}" for name in SAMPLE_NAMES)
            print(
                f"{feature_name:<11} {model_name:<14} plis a-d : {folds} | "
                f"accuracy {row['Accuracy'] * 100:.2f} % | F1 {row['Macro F1'] * 100:.2f} %"
            )
            if feature_name == "LBP + GLCM" and model_name == "svm":
                recalls = recall_score(y, predictions, labels=class_names, average=None)
                for name, recall in zip(class_names, recalls):
                    print(f"    rappel {name:<20} {recall * 100:6.2f} %")
                _save_confusion_matrix(
                    y,
                    predictions,
                    class_names,
                    "SVM, échantillons jamais vus",
                    FIGURES_DIR / "confusion_matrix_by_sample.png",
                )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = METRICS_DIR / "metrics_by_sample.csv"
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Résultats enregistrés dans : {output_path.resolve()}")
    return rows


if __name__ == "__main__":
    evaluate_by_sample()
