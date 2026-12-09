"""Crée le jeu de caractéristiques LBP seul, sans calculer de GLCM."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.lbp_features import extract_lbp_features
from src.preprocessing import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "features"


def create_lbp_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    radius: int = 3,
    points: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrait uniquement les histogrammes LBP et sauvegarde X, y et classes.

    L'ordre des images et labels est celui de ``load_dataset``; il est donc
    identique à celui utilisé par l'extraction LBP + GLCM.
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    images, labels, class_names = load_dataset(dataset_path)
    if not images:
        raise ValueError(f"Aucune image exploitable trouvée dans {dataset_path}.")

    # Chaque image grayscale prétraitée devient un histogramme LBP (26 bins
    # avec les paramètres par défaut), sans calcul ni appel GLCM.
    X_lbp = np.vstack(
        [extract_lbp_features(image, radius=radius, points=points) for image in images]
    ).astype(np.float32, copy=False)
    y_lbp = np.asarray(labels, dtype=str)
    class_names_array = np.asarray(class_names, dtype=str)

    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / "X_lbp.npy", X_lbp)
    np.save(output_path / "y_lbp.npy", y_lbp)
    np.save(output_path / "class_names.npy", class_names_array)

    print(f"Classes détectées : {class_names}")
    print(f"Nombre d'images : {len(images)}")
    print(f"Dimension des features LBP : {X_lbp.shape[1]}")
    print(f"Features et labels enregistrés dans : {output_path.resolve()}")

    return X_lbp, y_lbp, class_names_array


def main() -> None:
    """Point d'entrée CLI avec les chemins standards du projet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Dossier contenant un sous-dossier par classe.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Dossier de sortie des tableaux NumPy.",
    )
    parser.add_argument("--radius", type=int, default=3, help="Rayon du voisinage LBP.")
    parser.add_argument("--points", type=int, default=24, help="Nombre de points LBP.")
    args = parser.parse_args()

    create_lbp_dataset(
        args.dataset_path,
        args.output_path,
        radius=args.radius,
        points=args.points,
    )


if __name__ == "__main__":
    main()
