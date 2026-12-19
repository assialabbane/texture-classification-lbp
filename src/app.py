"""Interface Gradio pour classifier une image avec le modèle SVM + LBP."""

import gradio as gr
import numpy as np

from src.predict import predict_image


def predict_texture(image: np.ndarray | None) -> tuple[str, float]:
    """Retourne la classe prédite et la confiance du SVM en pourcentage."""
    if image is None:
        raise gr.Error("Veuillez importer une image.")
    predicted_class, confidence = predict_image(np.asarray(image))
    return predicted_class, round(confidence, 2)


demo = gr.Interface(
    fn=predict_texture,
    inputs=gr.Image(type="numpy", label="Image à classer"),
    outputs=[
        gr.Textbox(label="Classe prédite"),
        gr.Number(label="Confiance (%)"),
    ],
    title="Classification de textures avec LBP",
    description="Importez une image de texture, puis cliquez sur « Classer ».",
    submit_btn="Classer",
    clear_btn="Effacer",
    flagging_mode="never",
)


def main() -> None:
    """Démarre l'interface web locale."""
    demo.launch()


if __name__ == "__main__":
    main()
