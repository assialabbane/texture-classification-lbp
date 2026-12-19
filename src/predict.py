"""Prédit la classe de texture d'une image avec le SVM LBP + GLCM.

Utilisation : python -m src.predict chemin/vers/image.jpg
"""

import argparse
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.glcm_features import extract_glcm_features
from src.lbp_features import extract_lbp_features
from src.preprocessing import load_image, preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


@lru_cache(maxsize=1)
def load_artifacts():
    """Charge une seule fois le SVM final et son scaler."""
    paths = (MODELS_DIR / "svm_texture.pkl", MODELS_DIR / "scaler_texture.pkl")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Modèle absent, lancez d'abord python -m src.train : " + ", ".join(missing)
        )
    return tuple(joblib.load(path) for path in paths)


def predict_image(image: np.ndarray) -> tuple[str, float]:
    """Retourne la classe prédite et sa probabilité en pourcentage."""
    grayscale = preprocess_image(image)
    features = np.concatenate(
        (extract_lbp_features(grayscale), extract_glcm_features(grayscale))
    ).reshape(1, -1)
    model, scaler = load_artifacts()
    probabilities = model.predict_proba(scaler.transform(features))[0]
    best = int(np.argmax(probabilities))
    return str(model.classes_[best]), float(probabilities[best] * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classe une image de texture.")
    parser.add_argument("image", type=Path, help="Chemin de l'image à classer.")
    args = parser.parse_args()
    try:
        predicted_class, confidence = predict_image(load_image(args.image))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"Classe prédite : {predicted_class}")
    print(f"Confiance : {confidence:.2f} %")


if __name__ == "__main__":
    main()
