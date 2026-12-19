"""Entraîne les classifieurs texture sur les features fusionnées LBP + GLCM."""

from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import list_class_images


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
FEATURES_DIR = PROJECT_ROOT / "results" / "features"
MODELS_DIR = PROJECT_ROOT / "models"


def build_models() -> dict[str, object]:
    """Crée les trois classifieurs, non entraînés, avec leurs hyperparamètres.

    ``CalibratedClassifierCV`` fournit les probabilités du SVM ; il remplace
    ``SVC(probability=True)``, obsolète depuis scikit-learn 1.9.
    """
    return {
        "svm": CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"),
            ensemble=False,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        ),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }


def train_models(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, object]:
    """Entraîne et sauvegarde le SVM, la Random Forest et le KNN.

    Le scaler est ajusté uniquement sur les données d'entraînement. Les données
    de test sauvegardées restent brutes afin que l'évaluation puisse appliquer
    ce même scaler.
    """
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)
    X_path = features_dir / "X_lbp_glcm.npy"
    y_path = features_dir / "y.npy"
    class_names_path = features_dir / "class_names.npy"
    missing = [
        str(path)
        for path in (X_path, y_path, class_names_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Fichiers requis introuvables : " + ", ".join(missing))

    X = np.load(X_path, allow_pickle=False)
    y = np.load(y_path, allow_pickle=False)
    class_names_array = np.load(class_names_path, allow_pickle=False)
    if X.ndim != 2:
        raise ValueError(f"X_lbp_glcm doit être une matrice 2D, forme reçue : {X.shape}.")
    if y.ndim != 1:
        raise ValueError(f"y doit être un vecteur 1D, forme reçue : {y.shape}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X_lbp_glcm et y n'ont pas le même nombre d'exemples.")
    if X.shape[0] == 0 or not np.isfinite(X).all():
        raise ValueError("X_lbp_glcm est vide ou contient des valeurs non finies.")
    if class_names_array.ndim != 1 or class_names_array.size == 0:
        raise ValueError("class_names.npy doit contenir un vecteur de classes non vide.")

    class_names = [str(name) for name in class_names_array.tolist()]
    label_names = set(map(str, y.tolist()))
    if label_names != set(class_names):
        raise ValueError("Les labels de y.npy ne correspondent pas à class_names.npy.")

    # Comparer les artefacts aux images uniques actuellement sous dataset/raw pour bloquer
    # l'entraînement si X/y proviennent encore d'un ancien dataset.
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset courant introuvable : {DATASET_DIR}")
    dataset_class_directories = sorted(
        (path for path in DATASET_DIR.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    )
    current_class_names = [path.name for path in dataset_class_directories]
    current_image_counts = {
        class_directory.name: len(list_class_images(class_directory))
        for class_directory in dataset_class_directories
    }
    current_image_count = sum(current_image_counts.values())
    if set(current_class_names) != set(class_names) or X.shape[0] != current_image_count:
        raise ValueError(
            "Les features ne correspondent pas au dataset courant. "
            f"dataset/raw contient {current_image_count} images uniques dans "
            f"{len(current_class_names)} classes, tandis que X_lbp_glcm contient "
            f"{X.shape[0]} lignes. Relancez d'abord "
            "python -m src.create_features_dataset."
        )

    class_counts = Counter(map(str, y.tolist()))
    if class_counts != Counter(current_image_counts):
        raise ValueError(
            "La distribution des labels enregistrés ne correspond pas aux images "
            "de dataset/raw. Relancez python -m src.create_features_dataset."
        )
    print(f"Nombre total d'images : {X.shape[0]}")
    print(f"Nombre de classes : {len(class_names)}")
    print("Distribution des classes :")
    for class_name in class_names:
        print(f"  {class_name} : {class_counts[class_name]}")
    print(f"Nombre de features : {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    models = build_models()
    for model in models.values():
        model.fit(X_train_scaled, y_train)

    # Comparaison train/test pour le SVM sélectionné.
    svm = models["svm"]
    X_test_scaled = scaler.transform(X_test)
    train_accuracy = accuracy_score(y_train, svm.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, svm.predict(X_test_scaled))
    accuracy_gap = train_accuracy - test_accuracy

    print(f"Train accuracy : {train_accuracy * 100:.2f} %")
    print(f"Test accuracy  : {test_accuracy * 100:.2f} %")
    print(f"Ecart train-test : {accuracy_gap * 100:.2f} points")
    if accuracy_gap < 0.05:
        print("Pas d'indice fort d'overfitting")
    elif accuracy_gap <= 0.15:
        print("Possible léger overfitting")
    else:
        print("Risque élevé d'overfitting")

    # Dans chaque fold, le scaler est réajusté uniquement sur les données
    # d'entraînement de ce fold pour éviter une fuite depuis sa validation.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    svm_cv_pipeline = Pipeline(
        steps=[("scaler", StandardScaler()), ("svm", svm)]
    )
    cv_scores = cross_val_score(
        svm_cv_pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy",
    )
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
    formatted_scores = ", ".join(f"{score * 100:.2f} %" for score in cv_scores)
    print("Scores des 5 folds :")
    print(f"[{formatted_scores}]")
    print(f"Moyenne : {cv_mean * 100:.2f} %")
    print(f"Ecart-type : {cv_std * 100:.2f} %")
    if cv_std < 0.03:
        print("Résultats stables entre les folds")
    else:
        print("Variabilité importante entre les folds")

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["svm"], models_dir / "svm_texture.pkl")
    joblib.dump(models["random_forest"], models_dir / "random_forest_texture.pkl")
    joblib.dump(models["knn"], models_dir / "knn_texture.pkl")
    joblib.dump(scaler, models_dir / "scaler_texture.pkl")

    # Conserver les features brutes pour appliquer le scaler exactement une fois à l'évaluation.
    np.save(features_dir / "X_test_texture.npy", X_test)
    np.save(features_dir / "y_test_texture.npy", y_test)

    print(f"Exemples d'entraînement : {X_train.shape[0]}")
    print(f"Exemples de test : {X_test.shape[0]}")
    print(f"Nombre de features : {X.shape[1]}")
    print(f"Modèles et scaler enregistrés dans : {models_dir.resolve()}")
    print(f"Données de test enregistrées dans : {features_dir.resolve()}")
    return models


def main() -> None:
    """Lance l'entraînement avec les chemins standards du projet."""
    train_models()


if __name__ == "__main__":
    main()
