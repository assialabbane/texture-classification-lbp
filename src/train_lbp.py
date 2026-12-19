"""Entraîne un SVM sur la branche expérimentale LBP seule."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.train import build_models


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_ROOT / "results" / "features"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "metrics_lbp.csv"


def train_lbp_svm(features_dir: str | Path = FEATURES_DIR) -> dict[str, object]:
    """Évalue et entraîne le SVM LBP avec le split et CV de référence.

    Cette expérience ne modifie ni ne sauvegarde les modèles LBP + GLCM.
    Le scaler est ajusté sur le train pour le holdout et dans chaque fold pour
    la cross-validation, afin d'éviter toute fuite d'information.
    """
    features_dir = Path(features_dir)
    paths = {
        "X": features_dir / "X_lbp.npy",
        "y": features_dir / "y_lbp.npy",
        "classes": features_dir / "class_names.npy",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Fichiers LBP requis introuvables : " + ", ".join(missing))

    X = np.load(paths["X"], allow_pickle=False)
    y = np.load(paths["y"], allow_pickle=False)
    class_names = np.load(paths["classes"], allow_pickle=False)
    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X_lbp.npy doit être 2D et y_lbp.npy doit être 1D.")
    if X.shape[0] != y.shape[0] or X.shape[0] == 0:
        raise ValueError("Les features LBP et leurs labels ont des tailles incompatibles.")
    if not np.isfinite(X).all():
        raise ValueError("X_lbp.npy contient des valeurs non finies.")
    if set(map(str, y.tolist())) != set(map(str, class_names.tolist())):
        raise ValueError("Les labels LBP ne correspondent pas à class_names.npy.")

    print(f"Nombre total d'images : {X.shape[0]}")
    print(f"Nombre de classes : {len(class_names)}")
    print(f"Distribution des classes : {dict(Counter(map(str, y.tolist())))}")
    print(f"Dimension des features LBP : {X.shape[1]}")

    # Ces paramètres reproduisent le split de l'expérience LBP + GLCM.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    svm = build_models()["svm"]
    svm.fit(X_train_scaled, y_train)

    train_accuracy = accuracy_score(y_train, svm.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, svm.predict(X_test_scaled))
    print(f"Train accuracy : {train_accuracy * 100:.2f} %")
    print(f"Test accuracy  : {test_accuracy * 100:.2f} %")

    # Le scaler est placé dans le pipeline CV pour être ajusté séparément
    # sur les quatre folds d'entraînement à chaque itération.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_estimator = Pipeline(
        steps=[("scaler", StandardScaler()), ("svm", svm)]
    )
    cv_scores = cross_val_score(
        cv_estimator,
        X,
        y,
        cv=cv,
        scoring="accuracy",
    )
    print(
        "Scores des 5 folds : ["
        + ", ".join(f"{score * 100:.2f} %" for score in cv_scores)
        + "]"
    )
    print(f"Moyenne CV : {np.mean(cv_scores) * 100:.2f} %")
    print(f"Ecart-type CV : {np.std(cv_scores) * 100:.2f} %")

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Model", "Accuracy"])
        writer.writerow(["SVM", test_accuracy])

    return {"svm": svm, "scaler": scaler, "cv_scores": cv_scores}


def main() -> None:
    """Lance l'expérience LBP seule."""
    train_lbp_svm()


if __name__ == "__main__":
    main()
