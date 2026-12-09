"""Interface Gradio pour classifier une image avec le modèle SVM LBP + GLCM."""

from functools import lru_cache
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

from src.glcm_features import extract_glcm_features
from src.lbp_features import extract_lbp_features
from src.preprocessing import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FEATURES_DIR = PROJECT_ROOT / "results" / "features"


@lru_cache(maxsize=1)
def load_artifacts():
    """Charge une seule fois le SVM final, son scaler et les noms de classes."""
    required_files = {
        "model": MODELS_DIR / "svm_texture.pkl",
        "scaler": MODELS_DIR / "scaler_texture.pkl",
        "classes": FEATURES_DIR / "class_names.npy",
    }
    missing = [str(path) for path in required_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Artefacts requis absents. Lancez d'abord l'entraînement. Fichiers : "
            + ", ".join(missing)
        )

    model = joblib.load(required_files["model"])
    scaler = joblib.load(required_files["scaler"])
    class_names = np.load(required_files["classes"], allow_pickle=False).astype(str).tolist()
    return model, scaler, class_names


def predict_texture(image: np.ndarray | None) -> tuple[str, float]:
    """Prétraite l'image comme à l'entraînement, puis renvoie classe et score.

    La confiance affichée est la probabilité prédite par le SVM, convertie en
    pourcentage. Le SVM entraîné utilise ``probability=True``.
    """
    if image is None:
        raise gr.Error("Veuillez importer une image.")

    # gr.Image(type='numpy') fournit l'image importée sous forme de tableau.
    grayscale = preprocess_image(np.asarray(image))
    lbp_features = extract_lbp_features(grayscale, radius=3, points=24)
    glcm_features = extract_glcm_features(grayscale)
    combined_features = np.concatenate((lbp_features, glcm_features)).reshape(1, -1)

    model, scaler, class_names = load_artifacts()
    if combined_features.shape[1] != scaler.n_features_in_:
        raise ValueError(
            "Le modèle attend un nombre de features différent. "
            "Régénérez les features et réentraînez le modèle."
        )

    scaled_features = scaler.transform(combined_features)
    predicted_class = str(model.predict(scaled_features)[0])
    if predicted_class not in class_names:
        raise ValueError(f"Classe prédite absente de class_names.npy : {predicted_class}")
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Le modèle SVM sauvegardé ne fournit pas de probabilités.")

    probabilities = model.predict_proba(scaled_features)[0]
    model_classes = [str(name) for name in model.classes_]
    confidence = float(probabilities[model_classes.index(predicted_class)] * 100)
    return predicted_class, confidence


demo = gr.Interface(
    fn=predict_texture,
    inputs=gr.Image(type="numpy", label="Upload an image"),
    outputs=[
        gr.Textbox(label="Predicted class"),
        gr.Number(label="Confidence (%)"),
    ],
    title="Texture Classification using LBP + GLCM",
    description="Classification of surface textures using handcrafted features and SVM.",
)


def main() -> None:
    """Démarre l'interface web locale Gradio."""
    demo.launch()


if __name__ == "__main__":
    main()
