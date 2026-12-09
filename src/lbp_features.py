"""Extraction et visualisation des caractéristiques Local Binary Patterns."""

import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import local_binary_pattern


def extract_lbp_features(
    image: np.ndarray, radius: int = 3, points: int = 24
) -> np.ndarray:
    """Retourne l'histogramme LBP uniforme normalisé d'une image grayscale.

    Avec la méthode ``uniform``, l'histogramme comporte ``points + 2`` bins :
    les motifs uniformes et un bin pour les motifs non uniformes.

    Args:
        image: Image 2D en niveaux de gris, par exemple au format 128x128.
        radius: Rayon du voisinage LBP, strictement positif.
        points: Nombre de points échantillonnés autour du pixel, strictement
            positif. La combinaison habituelle est 8 * radius.

    Returns:
        Vecteur NumPy ``float32`` de longueur ``points + 2``, dont la somme
        vaut 1. Il peut être fourni directement à un estimateur scikit-learn.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("image doit être un tableau 2D grayscale non vide.")
    if radius <= 0 or points <= 0:
        raise ValueError("radius et points doivent être des entiers positifs.")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("image doit contenir des valeurs numériques.")

    # La carte de codes LBP est résumée par un histogramme de valeurs entières.
    lbp_image = local_binary_pattern(image, P=points, R=radius, method="uniform")
    bin_edges = np.arange(0, points + 3, dtype=np.float64)
    histogram, _ = np.histogram(lbp_image.ravel(), bins=bin_edges, density=False)

    # La normalisation L1 rend les features comparables quelle que soit la taille.
    histogram = histogram.astype(np.float32)
    total = histogram.sum()
    if total > 0:
        histogram /= total

    return histogram


def visualize_lbp(image: np.ndarray) -> tuple[plt.Figure, np.ndarray]:
    """Affiche l'image grayscale et sa carte LBP uniforme côte à côte.

    Returns:
        La figure et les axes matplotlib, pour permettre une personnalisation
        ou une sauvegarde ultérieure depuis un notebook.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("image doit être un tableau 2D grayscale non vide.")

    lbp_image = local_binary_pattern(image, P=24, R=3, method="uniform")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Image originale")
    axes[1].imshow(lbp_image, cmap="gray")
    axes[1].set_title("Carte LBP uniforme (P=24, R=3)")
    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    plt.show()
    return figure, axes
