"""Transforme chaque image de dataset/raw en un histogramme LBP de 26 valeurs."""

from collections import Counter
from pathlib import Path

import numpy as np

from src.lbp_features import extract_lbp_features
from src.preprocessing import load_dataset_with_paths
from src.sample_groups import get_sample_names


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
FEATURES_DIR = PROJECT_ROOT / "results" / "features"


def main() -> None:
    """Extrait les features LBP et enregistre les tableaux NumPy."""
    images, labels, class_names, paths = load_dataset_with_paths(DATASET_DIR)
    if not images:
        raise ValueError(f"Aucune image exploitable trouvée dans {DATASET_DIR}.")

    X = np.vstack([extract_lbp_features(image) for image in images])

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / "X_lbp.npy", X)
    np.save(FEATURES_DIR / "y.npy", np.asarray(labels, dtype=str))
    np.save(FEATURES_DIR / "samples.npy", get_sample_names(paths, labels))
    np.save(FEATURES_DIR / "class_names.npy", np.asarray(class_names, dtype=str))

    print("Nombre d'images par classe :")
    for class_name, count in Counter(labels).items():
        print(f"  {class_name} : {count}")
    print(f"Total : {X.shape[0]} images, {X.shape[1]} valeurs LBP par image")
    print(f"Fichiers enregistrés dans : {FEATURES_DIR}")


if __name__ == "__main__":
    main()
