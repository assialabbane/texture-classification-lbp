"""Chargement et prétraitement du dataset de textures organisé par classe."""

import hashlib
from pathlib import Path
import warnings

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = (128, 128)  # (largeur, hauteur), comme attendu par OpenCV


def load_image(path: str | Path) -> np.ndarray:
    """Charge une image et la retourne en RGB.

    Args:
        path: Chemin vers un fichier image.

    Raises:
        FileNotFoundError: Si le chemin ne désigne pas un fichier existant.
        ValueError: Si OpenCV ne peut pas décoder le fichier.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Fichier image introuvable : {image_path}")

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Convertit une image RGB en niveaux de gris et la redimensionne en 128x128.

    Une image déjà en niveaux de gris est également acceptée. Le résultat est
    un tableau NumPy 2D de forme (128, 128).
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("L'image fournie est vide ou invalide.")

    if image.ndim == 2:
        grayscale = image
    elif image.ndim == 3 and image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Format d'image non pris en charge : RGB ou niveaux de gris attendu.")

    return cv2.resize(grayscale, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def list_class_images(class_directory: Path) -> list[Path]:
    """Liste les images d'une classe en ne gardant qu'une copie de chaque fichier.

    Les copies exactes sont écartées : réparties entre entraînement et test,
    elles fausseraient l'évaluation. Aucun fichier n'est supprimé du disque.
    """
    unique_paths: list[Path] = []
    seen: set[str] = set()
    for path in sorted(class_directory.rglob("*"), key=lambda p: str(p).lower()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique_paths.append(path)
    return unique_paths


def load_dataset_with_paths(
    dataset_path: str | Path,
) -> tuple[list[np.ndarray], list[str], list[str], list[Path]]:
    """Charge les images classées dans des sous-dossiers et les prétraite.

    Chaque sous-dossier immédiat de ``dataset_path`` représente une classe.
    Les fichiers illisibles sont ignorés avec un avertissement, et les copies
    exactes d'une même image ne sont chargées qu'une fois.

    Returns:
        Un tuple ``(images, labels, class_names, paths)``. ``images`` contient les
        images prétraitées en 128x128 niveaux de gris, ``labels`` leur nom de
        classe correspondant, et ``class_names`` les sous-dossiers détectés.

    Raises:
        FileNotFoundError: Si le dossier racine n'existe pas.
        NotADirectoryError: Si le chemin racine n'est pas un dossier.
    """
    root = Path(dataset_path)
    if not root.exists():
        raise FileNotFoundError(f"Dossier dataset introuvable : {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Le chemin du dataset n'est pas un dossier : {root}")

    class_directories = sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    )
    class_names = [directory.name for directory in class_directories]
    images: list[np.ndarray] = []
    labels: list[str] = []
    paths: list[Path] = []

    for class_directory in class_directories:
        for image_path in list_class_images(class_directory):
            try:
                rgb_image = load_image(image_path)
                images.append(preprocess_image(rgb_image))
                labels.append(class_directory.name)
                paths.append(image_path)
            except (OSError, ValueError, cv2.error) as error:
                warnings.warn(f"Image ignorée ({image_path}) : {error}", stacklevel=2)

    if not class_names:
        warnings.warn(f"Aucun sous-dossier de classe trouvé dans {root}.", stacklevel=2)
    if not images:
        warnings.warn(f"Aucune image exploitable trouvée dans {root}.", stacklevel=2)

    return images, labels, class_names, paths


def load_dataset(dataset_path: str | Path) -> tuple[list[np.ndarray], list[str], list[str]]:
    """Comme ``load_dataset_with_paths``, sans les chemins des images."""
    return load_dataset_with_paths(dataset_path)[:3]
