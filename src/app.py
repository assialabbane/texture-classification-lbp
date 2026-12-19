"""Interface Gradio pour classifier une image avec le modèle SVM LBP + GLCM."""

import gradio as gr
import numpy as np

from src.predict import predict_image


def predict_texture(image: np.ndarray | None) -> tuple[str, float]:
    """Prétraite l'image comme à l'entraînement, puis renvoie classe et score.

    La confiance affichée est la probabilité prédite par le SVM, convertie en
    pourcentage.
    """
    if image is None:
        raise gr.Error("Veuillez importer une image.")

    # gr.Image(type='numpy') fournit l'image importée sous forme de tableau RGB.
    return predict_image(np.asarray(image))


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
