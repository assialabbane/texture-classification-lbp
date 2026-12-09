"""Copie une sélection d'images JPG vers dataset/raw sans modifier la source."""

import argparse
import csv
import filecmp
import shutil
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "dataset" / "raw_original"
DEFAULT_DESTINATION = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_SUMMARY = PROJECT_ROOT / "results" / "selected_dataset_summary.csv"

SELECTED_CLASSES = (
    "KTH_aluminium_foil",
    "KTH_cotton",
    "KTH_cork",
    "Kyberge_blanket1",
    "Kyberge_grass1",
    "Kyberge_stone1",
)
SPLIT_DIRECTORY_NAMES = {"train", "valid", "validation", "test"}


def discover_source_classes(source_root: Path) -> dict[str, list[Path]]:
    """Retourne les chemins des classes, qu'elles soient directes ou splitées.

    Sont acceptées les structures ``raw_original/<classe>/`` et
    ``raw_original/train/<classe>/`` avec éventuellement ``valid/`` ou
    ``test/``. Les répertoires portant le même nom sont regroupés.
    """
    class_directories: dict[str, list[Path]] = defaultdict(list)
    root_directories = [path for path in source_root.iterdir() if path.is_dir()]

    for directory in root_directories:
        if directory.name.lower() in SPLIT_DIRECTORY_NAMES:
            for class_directory in directory.iterdir():
                if class_directory.is_dir():
                    class_directories[class_directory.name].append(class_directory)
        else:
            class_directories[directory.name].append(directory)

    return dict(class_directories)


def _prepare_copy_plan(
    source_root: Path,
    destination_root: Path,
    selected_classes: tuple[str, ...],
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Valide les classes, JPG et collisions avant de commencer toute copie."""
    if not source_root.exists():
        raise FileNotFoundError(f"Dossier source introuvable : {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"Le chemin source n'est pas un dossier : {source_root}")

    source_classes = discover_source_classes(source_root)
    missing_classes = [name for name in selected_classes if name not in source_classes]
    if missing_classes:
        raise FileNotFoundError(
            "Classes absentes du dataset source : " + ", ".join(missing_classes)
        )

    source_images: dict[str, list[Path]] = {}
    non_jpg_counts: dict[str, int] = {}
    empty_classes = []
    for class_name in selected_classes:
        class_files = [
            path
            for class_directory in source_classes[class_name]
            for path in class_directory.rglob("*")
            if path.is_file()
        ]
        jpg_files = sorted(
            (path for path in class_files if path.suffix.lower() == ".jpg"),
            key=lambda path: str(path).lower(),
        )
        source_images[class_name] = jpg_files
        non_jpg_counts[class_name] = len(class_files) - len(jpg_files)
        if not jpg_files:
            empty_classes.append(class_name)

        # Les images sont copiées à plat : un même nom dans plusieurs splits
        # serait ambigu, et aucun fichier ne sera renommé pour le contourner.
        names = [path.name for path in jpg_files]
        duplicate_names = sorted(name for name, count in Counter(names).items() if count > 1)
        if duplicate_names:
            raise FileExistsError(
                f"Noms JPG dupliqués pour {class_name} entre les dossiers source : "
                + ", ".join(duplicate_names[:10])
            )

    if empty_classes:
        raise FileNotFoundError(
            "Aucune image .jpg trouvée pour les classes : " + ", ".join(empty_classes)
        )

    # Ne jamais mélanger silencieusement les anciennes données présentes dans raw/.
    if destination_root.exists():
        unexpected_entries = [
            path.name
            for path in destination_root.iterdir()
            if path.name != ".gitkeep" and path.name not in selected_classes
        ]
        if unexpected_entries:
            raise FileExistsError(
                f"La destination {destination_root} contient déjà des éléments non sélectionnés : "
                + ", ".join(unexpected_entries)
                + ". Déplacez-les manuellement vers une sauvegarde avant de relancer; "
                "le script ne supprime rien."
            )

        # Vérifier les collisions et fichiers inattendus dans les classes existantes.
        for class_name, image_paths in source_images.items():
            class_destination = destination_root / class_name
            if not class_destination.exists():
                continue
            expected_names = {path.name for path in image_paths}
            existing_files = [path for path in class_destination.rglob("*") if path.is_file()]
            unexpected_files = [
                path for path in existing_files if path.name not in expected_names
            ]
            if unexpected_files:
                raise FileExistsError(
                    f"La destination {class_destination} contient des fichiers non prévus; "
                    "le script ne les supprimera pas."
                )
            for source_image in image_paths:
                target_image = class_destination / source_image.name
                if target_image.exists() and not filecmp.cmp(
                    source_image, target_image, shallow=False
                ):
                    raise FileExistsError(
                        f"Collision avec un contenu différent : {target_image}. "
                        "Le fichier existant n'a pas été remplacé."
                    )

    return source_images, non_jpg_counts


def select_texture_classes(
    source_root: str | Path = DEFAULT_SOURCE,
    destination_root: str | Path = DEFAULT_DESTINATION,
    summary_path: str | Path = DEFAULT_SUMMARY,
    selected_classes: tuple[str, ...] = SELECTED_CLASSES,
) -> list[dict[str, object]]:
    """Copie les JPG sélectionnés, puis enregistre le comptage CSV.

    Les noms de fichiers sont préservés. Le script n'efface ni ne renomme
    aucun fichier; les collisions non identiques arrêtent la copie.
    """
    source_root = Path(source_root)
    destination_root = Path(destination_root)
    summary_path = Path(summary_path)
    source_images, non_jpg_counts = _prepare_copy_plan(
        source_root, destination_root, selected_classes
    )

    print("Classes sélectionnées :")
    for class_name in selected_classes:
        print(f"- {class_name}")

    for class_name in selected_classes:
        class_destination = destination_root / class_name
        class_destination.mkdir(parents=True, exist_ok=True)
        for source_image in source_images[class_name]:
            target_image = class_destination / source_image.name
            # Déjà existant seulement s'il est identique, vérifié au précontrôle.
            if not target_image.exists():
                shutil.copy2(source_image, target_image)
        if non_jpg_counts[class_name]:
            print(
                f"Fichiers non JPG ignorés pour {class_name} : "
                f"{non_jpg_counts[class_name]}"
            )

    summary = [
        {"class_name": class_name, "image_count": len(source_images[class_name])}
        for class_name in selected_classes
    ]
    _print_summary_table(summary)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("class_name", "image_count"))
        writer.writeheader()
        writer.writerows(summary)

    print(f"Résumé CSV enregistré dans : {summary_path.resolve()}")
    print(f"Images copiées dans : {destination_root.resolve()}")
    return summary


def _print_summary_table(summary: list[dict[str, object]]) -> None:
    """Affiche les effectifs des classes copiées dans un tableau aligné."""
    class_width = max(
        len("Classe"), *(len(str(row["class_name"])) for row in summary)
    )
    count_width = max(
        len("Nombre images"), *(len(str(row["image_count"])) for row in summary)
    )
    print("\n")
    print(f"{'Classe':<{class_width}}  {'Nombre images':>{count_width}}")
    print("-" * (class_width + count_width + 2))
    for row in summary:
        print(
            f"{row['class_name']:<{class_width}}  "
            f"{row['image_count']:>{count_width}}"
        )


def main() -> None:
    """Point d'entrée CLI pour créer le sous-ensemble de classes sélectionnées."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    try:
        select_texture_classes(args.source, args.destination, args.summary)
    except (FileNotFoundError, NotADirectoryError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
