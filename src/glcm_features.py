"""Extraction de caractéristiques de texture avec les propriétés GLCM."""

import numpy as np
from skimage.feature import graycomatrix, graycoprops


GLCM_DISTANCES = (1, 2, 3)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPERTIES = ("contrast", "homogeneity", "energy", "correlation")
GRAY_LEVELS = 256


def extract_glcm_features(image: np.ndarray) -> np.ndarray:
    """Calcule un vecteur normalisé de propriétés GLCM d'une image grayscale.

    La GLCM est calculée pour 3 distances et 4 angles, puis les quatre
    propriétés sont extraites pour chacune des 12 configurations. Le vecteur
    final contient 48 valeurs, dans l'ordre des propriétés défini par
    ``GLCM_PROPERTIES``. Chaque propriété est ramenée à son intervalle usuel
    [0, 1] : contraste divisé par ``(niveaux - 1)^2``, homogénéité et énergie
    conservées dans [0, 1], et corrélation remappée de [-1, 1] vers [0, 1].

    Args:
        image: Tableau numérique 2D en niveaux de gris (habituellement 128x128
            et uint8 après le prétraitement du projet).

    Returns:
        Tableau ``float32`` de longueur 48, directement utilisable comme
        features par scikit-learn.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("image doit être un tableau 2D grayscale non vide.")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("image doit contenir uniquement des valeurs numériques finies.")
    if image.min() < 0 or image.max() > GRAY_LEVELS - 1:
        raise ValueError("Les niveaux de gris doivent être compris entre 0 et 255.")

    # graycomatrix attend des niveaux entiers : les images du prétraitement sont uint8.
    grayscale = np.rint(image).astype(np.uint8, copy=False)
    co_occurrences = graycomatrix(
        grayscale,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GRAY_LEVELS,
        symmetric=True,
        normed=True,
    )

    feature_groups = []
    for property_name in GLCM_PROPERTIES:
        property_values = graycoprops(co_occurrences, property_name).astype(np.float64)

        if property_name == "contrast":
            property_values /= (GRAY_LEVELS - 1) ** 2
        elif property_name == "correlation":
            property_values = (property_values + 1.0) / 2.0

        # Limiter les petites erreurs d'arrondi aux bornes théoriques.
        property_values = np.nan_to_num(property_values, nan=0.0, posinf=1.0, neginf=0.0)
        feature_groups.append(np.clip(property_values, 0.0, 1.0).ravel())

    return np.concatenate(feature_groups).astype(np.float32, copy=False)
