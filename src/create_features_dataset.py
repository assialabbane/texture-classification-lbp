"""Génère et sauvegarde des features LBP et GLCM sur le dataset brut."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.lbp_features import extract_lbp_features
from src.glcm_features import extract_glcm_features
from src.preprocessing import load_dataset_with_paths
from src.sample_groups import get_sample_names


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_features_dataset(
    dataset_path: Path,
    output_path: Path,
    radius: int = 3,
    points: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrait séparément LBP et GLCM, puis sauvegarde les features combinées.

    ``X_lbp_glcm`` concatène l'histogramme LBP et les propriétés GLCM pour
    chaque image. Les vecteurs sont alignés avec ``y`` et les classes détectées.
    """
    images, labels, class_names, paths = load_dataset_with_paths(dataset_path)
    if not images:
        raise ValueError(f"Aucune image exploitable trouvée dans {dataset_path}.")

    # Chaque ligne combine l'histogramme LBP (26 valeurs par défaut) et les
    # propriétés GLCM (48 valeurs), soit 74 features par image par défaut.
    lbp_vectors = []
    glcm_vectors = []
    for image in images:
        lbp_vectors.append(extract_lbp_features(image, radius=radius, points=points))
        glcm_vectors.append(extract_glcm_features(image))

    X_lbp = np.vstack(lbp_vectors).astype(np.float32, copy=False)
    X_glcm = np.vstack(glcm_vectors).astype(np.float32, copy=False)
    X_lbp_glcm = np.hstack((X_lbp, X_glcm)).astype(np.float32, copy=False)
    y = np.asarray(labels, dtype=str)
    class_names_array = np.asarray(class_names, dtype=str)

    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / "X_lbp_glcm.npy", X_lbp_glcm)
    np.save(output_path / "y.npy", y)
    np.save(output_path / "samples.npy", get_sample_names(paths, labels))
    np.save(output_path / "class_names.npy", class_names_array)

    return X_lbp_glcm, y, class_names_array


def main() -> None:
    """Point d'entrée CLI avec chemins par défaut relatifs à la racine projet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "raw",
        help="Dossier contenant un sous-dossier par classe.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "features",
        help="Dossier de sortie pour les fichiers .npy.",
    )
    parser.add_argument("--radius", type=int, default=3, help="Rayon du voisinage LBP.")
    parser.add_argument("--points", type=int, default=24, help="Nombre de points LBP.")
    args = parser.parse_args()

    X_lbp_glcm, y, class_names = create_features_dataset(
        args.dataset_path, args.output_path, radius=args.radius, points=args.points
    )
    print(f"Dataset source : {(args.dataset_path).resolve()}")
    print(f"Classes détectées : {class_names.tolist()}")
    class_counts = Counter(y.tolist())
    print("Nombre d'images par classe :")
    for class_name in class_names:
        print(f"  {class_name} : {class_counts[class_name]}")
    print(f"Images/features : {X_lbp_glcm.shape[0]}")
    print(f"Dimension finale des features : {X_lbp_glcm.shape[1]}")
    print(f"Labels : {y.shape}")
    print(f"Fichiers enregistrés dans : {args.output_path.resolve()}")


if __name__ == "__main__":
    main()
