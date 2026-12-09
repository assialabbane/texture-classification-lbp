"""Sélectionne des images KTH-TIPS2-b pour une évaluation externe séparée."""

import argparse
import csv
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_SOURCE_NAME = "kth-tips2-b_col_200x200_additions"
DESTINATION_DIR = DATASET_DIR / "external_test"
SUMMARY_PATH = PROJECT_ROOT / "results" / "metrics" / "kth_tips2_external_summary.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_MAPPING = {
    "aluminium_foil": "KTH_aluminium_foil",
    "cotton": "KTH_cotton",
    "cork": "KTH_cork",
}


def find_dataset_root(dataset_dir: Path = DATASET_DIR) -> Path:
    """Trouve automatiquement le dossier additionnel KTH-TIPS2-b sous dataset/."""
    matches = sorted(
        (
            path
            for path in Path(dataset_dir).rglob("*")
            if path.is_dir()
            and path.name.casefold() == DEFAULT_SOURCE_NAME.casefold()
        ),
        key=lambda path: str(path).casefold(),
    )
    if not matches:
        raise FileNotFoundError(
            f"Dossier '{DEFAULT_SOURCE_NAME}' introuvable sous {Path(dataset_dir)}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            "Plusieurs dossiers KTH-TIPS2-b correspondants ont été trouvés :\n"
            + "\n".join(str(path) for path in matches)
            + "\nPrécisez la source avec --source."
        )
    return matches[0]


def image_files(directory: Path) -> list[Path]:
    """Retourne les images JPG/JPEG/PNG d'un dossier, sous-dossiers compris."""
    return sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path).casefold(),
    )


def select_varied_images(class_directory: Path, limit: int) -> list[Path]:
    """Choisit un nombre borné d'images réparties entre sous-dossiers/échantillons."""
    files = image_files(class_directory)
    if len(files) <= limit:
        return files

    groups: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        relative_parent = path.parent.relative_to(class_directory)
        group_name = relative_parent.parts[0] if relative_parent.parts else "root"
        groups[group_name].append(path)

    group_items = [(name, groups[name]) for name in sorted(groups)]
    quotas = [min(len(items), math.ceil(limit / len(group_items))) for _, items in group_items]
    while sum(quotas) > limit:
        index = max(range(len(quotas)), key=lambda i: quotas[i])
        quotas[index] -= 1
    while sum(quotas) < limit:
        eligible = [i for i, (_, items) in enumerate(group_items) if quotas[i] < len(items)]
        if not eligible:
            break
        index = min(eligible, key=lambda i: quotas[i])
        quotas[index] += 1

    selected: list[Path] = []
    for (_, items), quota in zip(group_items, quotas):
        if quota <= 0:
            continue
        if quota == len(items):
            selected.extend(items)
        elif quota == 1:
            selected.append(items[len(items) // 2])
        else:
            indices = [round(i * (len(items) - 1) / (quota - 1)) for i in range(quota)]
            selected.extend(items[index] for index in indices)
    return sorted(selected, key=lambda path: str(path).casefold())


def print_source_summary(source_root: Path, class_directories: list[Path]) -> None:
    """Affiche les classes détectées et les nombres d'images correspondants."""
    print(f"Chemin KTH-TIPS2-b trouvé : {source_root.resolve()}")
    print("Classes disponibles :")
    for index, directory in enumerate(class_directories, start=1):
        print(f"{index}. {directory.name}")
    print("\nClasse source                 Images")
    print("-----------------------------------")
    for directory in class_directories:
        print(f"{directory.name:<29} {len(image_files(directory)):>6}")


def prepare_external_dataset(source_root: Path, max_images: int = 30) -> list[dict[str, object]]:
    """Copie au plus ``max_images`` images par classe compatible, sans écrasement."""
    if max_images <= 0:
        raise ValueError("--max-images doit être un entier positif.")
    source_root = Path(source_root)
    if not source_root.is_dir():
        raise NotADirectoryError(f"Le dossier source n'est pas un dossier : {source_root}")

    class_directories = sorted(
        (path for path in source_root.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    if not class_directories:
        raise ValueError(f"Aucun dossier de classe trouvé dans {source_root}.")
    print_source_summary(source_root, class_directories)

    source_by_name = {path.name.casefold(): path for path in class_directories}
    rows: list[dict[str, object]] = []
    for source_class, target_class in CLASS_MAPPING.items():
        source_directory = source_by_name.get(source_class.casefold())
        target_directory = DESTINATION_DIR / target_class
        target_directory.mkdir(parents=True, exist_ok=True)

        selected = (
            select_varied_images(source_directory, max_images)
            if source_directory is not None
            else []
        )
        if source_directory is None:
            print(f"Classe source absente : {source_class} (aucune image copiée)")

        for source_image in selected:
            relative_parent = source_image.parent.relative_to(source_directory)
            sample_name = relative_parent.parts[0] if relative_parent.parts else "root"
            safe_sample_name = "_".join(
                part for part in sample_name.replace(" ", "_").split("_") if part
            )
            target_name = (
                f"kth_tips2b_{safe_sample_name}_{source_image.stem}"
                f"{source_image.suffix}"
            )
            target_path = target_directory / target_name
            if not target_path.exists():
                shutil.copy2(source_image, target_path)

        rows.append(
            {
                "class_name": target_class,
                "image_count": len(selected),
                "source": "KTH-TIPS2-b",
            }
        )

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["class_name", "image_count", "source"])
        writer.writeheader()
        writer.writerows(rows)

    print("\nClasse                 Nombre images")
    print("------------------------------------")
    for row in rows:
        print(f"{row['class_name']:<23} {row['image_count']:>6}")
    print(f"\nRésumé enregistré : {SUMMARY_PATH.resolve()}")
    print("\nStructure créée/préparée :")
    print("dataset/external_test/")
    for target_class in CLASS_MAPPING.values():
        print(f"    {target_class}/")
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="Chemin explicite vers le dossier KTH-TIPS2-b (sinon détection automatique).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=30,
        help="Nombre maximal d'images copiées par classe (30 par défaut).",
    )
    args = parser.parse_args()
    source_root = args.source if args.source else find_dataset_root()
    prepare_external_dataset(source_root, max_images=args.max_images)


if __name__ == "__main__":
    main()
