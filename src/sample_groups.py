"""Associe chaque image à l'échantillon physique photographié.

Dans les classes KTH, les fichiers sont numérotés par échantillon : les 432
dernières images forment quatre blocs de 108 (échantillons a, b, c, d de
KTH-TIPS2-b). Les 81 premières images de ``KTH_cotton`` montrent le même tissu
que l'échantillon d (72 en sont des copies exactes) et lui sont rattachées.

Les classes Kyberge ne contiennent qu'un seul échantillon par matériau. Elles
sont coupées en quatre blocs consécutifs de 40 images : leurs images de test
proviennent donc toujours de la même surface que leurs images d'entraînement.
"""

from pathlib import Path

import numpy as np


SAMPLE_NAMES = ("a", "b", "c", "d")
KTH_IMAGES_PER_SAMPLE = 108
KTH_CLASS_SIZES = {
    "KTH_aluminium_foil": 432,
    "KTH_cork": 432,
    "KTH_cotton": 513,
}
KYBERGE_IMAGES_PER_BLOCK = 40


def get_sample_name(image_path: str | Path, class_name: str) -> str:
    """Retourne l'échantillon (a, b, c ou d) d'après la classe et le numéro."""
    number = int(Path(image_path).stem)
    if class_name in KTH_CLASS_SIZES:
        first_kth2_image = KTH_CLASS_SIZES[class_name] - 4 * KTH_IMAGES_PER_SAMPLE
        if 0 <= number < first_kth2_image:
            return "d"
        index = (number - first_kth2_image) // KTH_IMAGES_PER_SAMPLE
    elif class_name.startswith("Kyberge_"):
        index = number // KYBERGE_IMAGES_PER_BLOCK
    else:
        raise ValueError(f"Échantillons inconnus pour la classe : {class_name}")
    if not 0 <= index < len(SAMPLE_NAMES):
        raise ValueError(f"Numéro d'image inattendu : {image_path}")
    return SAMPLE_NAMES[index]


def get_sample_names(image_paths: list[Path], labels: list[str]) -> np.ndarray:
    """Version vectorielle de ``get_sample_name``."""
    return np.asarray(
        [get_sample_name(path, label) for path, label in zip(image_paths, labels)],
        dtype=str,
    )
