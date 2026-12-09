"""Analyse le dataset brut et prépare, au besoin, un squelette de sélection.

Le script ne déplace, ne copie, ne renomme et ne supprime aucune image.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "results" / "dataset_summary.csv"
DEFAULT_SELECTED_PATH = PROJECT_ROOT / "dataset" / "selected_classes"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_DIRECTORY_NAMES = {"train", "valid", "validation", "test"}


def rename_classes(class_names: Iterable[str]) -> dict[str, str]:
    """Construit une correspondance de noms sans renommer les dossiers.

    Le préfixe ``KTH_`` est retiré des noms qui le possèdent. Cette fonction
    prépare les futurs labels normalisés et n'effectue aucune opération sur
    le système de fichiers.
    """
    return {
        class_name: class_name.removeprefix("KTH_")
        for class_name in class_names
    }


def _discover_classes(dataset_path: Path) -> dict[str, list[Path]]:
    """Repère les dossiers de classes dans une arborescence simple ou splitée.

    Les structures ``raw/<classe>/`` et ``raw/train/<classe>/`` +
    ``raw/valid/<classe>/`` sont prises en charge. Les chemins homonymes sont
    regroupés pour obtenir un comptage total par classe.
    """
    root_directories = [path for path in dataset_path.iterdir() if path.is_dir()]
    class_directories: dict[str, list[Path]] = defaultdict(list)

    split_directories = [
        path for path in root_directories if path.name.lower() in SPLIT_DIRECTORY_NAMES
    ]
    direct_class_directories = [
        path for path in root_directories if path.name.lower() not in SPLIT_DIRECTORY_NAMES
    ]

    for class_directory in direct_class_directories:
        class_directories[class_directory.name].append(class_directory)

    for split_directory in split_directories:
        for class_directory in split_directory.iterdir():
            if class_directory.is_dir():
                class_directories[class_directory.name].append(class_directory)

    return {
        class_name: sorted(paths, key=lambda path: str(path).lower())
        for class_name, paths in sorted(
            class_directories.items(), key=lambda item: item[0].lower()
        )
    }


def analyze_dataset(dataset_path: str | Path) -> list[dict[str, object]]:
    """Analyse les classes, fichiers image et problèmes dans le dataset.

    ``image_count`` est le nombre d'images avec une extension connue qui ont
    pu être décodées par OpenCV. Les fichiers non image et images corrompues
    sont signalés séparément dans le terminal.
    """
    root = Path(dataset_path)
    if not root.exists():
        raise FileNotFoundError(f"Dossier du dataset introuvable : {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Le chemin du dataset n'est pas un dossier : {root}")

    classes = _discover_classes(root)
    print("Classes détectées :")
    for index, class_name in enumerate(classes, start=1):
        print(f"{index}. {class_name}")
    if not classes:
        print("Aucune classe détectée.")

    summary: list[dict[str, object]] = []
    empty_directories: list[Path] = []
    non_image_files: list[Path] = []
    corrupted_images: list[Path] = []

    for class_name, class_paths in classes.items():
        image_count = 0
        extensions: Counter[str] = Counter()

        for class_path in class_paths:
            files = [path for path in class_path.rglob("*") if path.is_file()]
            directories = [
                class_path,
                *(path for path in class_path.rglob("*") if path.is_dir()),
            ]
            for directory in directories:
                if not any(child.is_file() for child in directory.rglob("*")):
                    empty_directories.append(directory)

            for file_path in files:
                extension = file_path.suffix.lower()
                if extension not in IMAGE_EXTENSIONS:
                    non_image_files.append(file_path)
                    continue

                extensions[extension] += 1
                try:
                    decoded = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
                except cv2.error:
                    decoded = None
                if decoded is None:
                    corrupted_images.append(file_path)
                else:
                    image_count += 1

        summary.append(
            {
                "class_name": class_name,
                "image_count": image_count,
                "extensions": sorted(extensions),
            }
        )

    # Tableau récapitulatif compact, avec les extensions en plus du comptage.
    class_width = max(
        len("Classe"),
        *(len(str(row["class_name"])) for row in summary),
    )
    image_width = max(len("Images"), *(len(str(row["image_count"])) for row in summary))
    extension_width = max(
        len("Extensions"),
        *(len(", ".join(row["extensions"]) or "aucune") for row in summary),
    )
    print("\n")
    print(
        f"{'Classe':<{class_width}}  {'Images':>{image_width}}  "
        f"{'Extensions':<{extension_width}}"
    )
    print("-" * (class_width + image_width + extension_width + 4))
    for row in summary:
        extensions = ", ".join(row["extensions"]) or "aucune"
        print(
            f"{row['class_name']:<{class_width}}  "
            f"{row['image_count']:>{image_width}}  "
            f"{extensions:<{extension_width}}"
        )

    print("\nVérifications :")
    _print_paths("Dossiers de classe vides", empty_directories)
    _print_paths("Fichiers non images", non_image_files)
    _print_paths("Images corrompues ou illisibles", corrupted_images)

    return summary


def save_summary(summary: list[dict[str, object]], output_path: str | Path) -> Path:
    """Écrit le résumé demandé au format CSV ``class_name,image_count``."""
    csv_path = Path(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("class_name", "image_count"))
        writer.writeheader()
        for row in summary:
            writer.writerow(
                {"class_name": row["class_name"], "image_count": row["image_count"]}
            )
    print(f"Résumé CSV enregistré dans : {csv_path.resolve()}")
    return csv_path


def create_selected_structure(
    class_names: Iterable[str],
    selected_path: str | Path = DEFAULT_SELECTED_PATH,
) -> list[Path]:
    """Crée des dossiers vides pour les classes choisies, sans toucher aux images."""
    destination = Path(selected_path)
    destination.mkdir(parents=True, exist_ok=True)
    created_directories = []
    for class_name in class_names:
        class_directory = destination / class_name
        class_directory.mkdir(parents=True, exist_ok=True)
        created_directories.append(class_directory)
    print(
        f"Structure de sélection préparée dans {destination.resolve()} "
        f"({len(created_directories)} dossier(s)); aucune image n'a été copiée ou déplacée."
    )
    return created_directories


def _print_paths(title: str, paths: list[Path]) -> None:
    """Affiche les éléments trouvés pour une catégorie de vérification."""
    print(f"{title} : {len(paths)}")
    for path in paths:
        print(f"  - {path}")
    if not paths:
        print("  Aucun.")


def main() -> None:
    """Point d'entrée CLI pour analyser le dataset et ses éventuelles sélections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Racine du dataset (par défaut : dataset/raw).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Chemin du résumé CSV.",
    )
    parser.add_argument(
        "--selected-classes",
        nargs="+",
        metavar="CLASS",
        help="Prépare des dossiers vides pour les classes indiquées.",
    )
    parser.add_argument(
        "--selected-path",
        type=Path,
        default=DEFAULT_SELECTED_PATH,
        help="Destination de la structure sélectionnée.",
    )
    parser.add_argument(
        "--preview-renamed-classes",
        action="store_true",
        help="Affiche la correspondance de noms KTH_ sans renommer de dossier.",
    )
    args = parser.parse_args()

    summary = analyze_dataset(args.dataset_path)
    save_summary(summary, args.output_csv)
    detected_classes = [str(row["class_name"]) for row in summary]

    if args.selected_classes:
        unknown = sorted(set(args.selected_classes) - set(detected_classes))
        if unknown:
            parser.error("Classes non détectées : " + ", ".join(unknown))
        create_selected_structure(args.selected_classes, args.selected_path)

    if args.preview_renamed_classes:
        print("\nCorrespondance proposée (aucun dossier renommé) :")
        for old_name, new_name in rename_classes(detected_classes).items():
            if old_name != new_name:
                print(f"  {old_name} -> {new_name}")


if __name__ == "__main__":
    main()
