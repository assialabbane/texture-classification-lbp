"""Trace la comparaison d'accuracy entre les features LBP et LBP + GLCM."""

import csv
from pathlib import Path

import matplotlib

# Le graphique est écrit dans un fichier sans ouvrir de fenêtre interactive.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "lbp_vs_lbp_glcm_comparison.png"
VALIDATION_OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "internal_vs_external_comparison.png"
LBP_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "metrics_lbp.csv"
BY_SAMPLE_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "metrics_by_sample.csv"
INTERNAL_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "metrics.csv"
EXTERNAL_RESULTS_PATH = PROJECT_ROOT / "results" / "metrics" / "external_test_results.csv"

METHODS = ("LBP", "LBP + GLCM")


def create_comparison_plot(output_path: str | Path = OUTPUT_PATH) -> Path:
    """Crée et sauvegarde le graphique comparatif demandé."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Les scores sont lus dans les CSV, jamais recopiés à la main.
    random_split = (
        _read_internal_svm_accuracy(LBP_METRICS_PATH),
        _read_internal_svm_accuracy(INTERNAL_METRICS_PATH),
    )
    by_sample = tuple(_read_by_sample_accuracy(method) for method in METHODS)
    width = 0.36
    figure, axis = plt.subplots(figsize=(8, 5))
    for offset, values, label, color in (
        (-width / 2, random_split, "Random split", "steelblue"),
        (width / 2, by_sample, "Unseen samples", "seagreen"),
    ):
        positions = [index + offset for index in range(len(METHODS))]
        bars = axis.bar(positions, values, width, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=4)
    axis.set_title("SVM accuracy: LBP vs LBP + GLCM")
    axis.set_xlabel("Feature extraction method")
    axis.set_ylabel("Accuracy (%)")
    axis.set_xticks(range(len(METHODS)), METHODS)
    axis.set_ylim(0, 125)
    axis.set_yticks(range(0, 101, 20))
    axis.legend(loc="upper center", ncols=2)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Graphique enregistré dans : {output_path.resolve()}")
    return output_path


def _read_internal_svm_accuracy(metrics_path: Path = INTERNAL_METRICS_PATH) -> float:
    """Lit l'accuracy du SVM interne dans le CSV produit par evaluate.py."""
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Métriques internes introuvables : {metrics_path}")
    with metrics_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            if row.get("Model", "").strip().casefold() == "svm":
                return float(row["Accuracy"]) * 100
    raise ValueError(f"Aucune ligne SVM trouvée dans {metrics_path}.")


def _read_by_sample_accuracy(method: str, path: Path = BY_SAMPLE_METRICS_PATH) -> float:
    """Lit l'accuracy du SVM produite par evaluate_by_sample.py."""
    if not path.is_file():
        raise FileNotFoundError(f"Métriques par échantillon introuvables : {path}")
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["Features"] == method and row["Model"] == "svm":
                return float(row["Accuracy"]) * 100
    raise ValueError(f"Aucune ligne SVM / {method} dans {path}.")


def _read_external_accuracy(results_path: Path = EXTERNAL_RESULTS_PATH) -> float:
    """Calcule l'accuracy du lot externe à partir des décisions image par image."""
    if not results_path.is_file():
        raise FileNotFoundError(f"Résultats externes introuvables : {results_path}")
    with results_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"Aucun résultat externe trouvé dans {results_path}.")
    correct_count = sum(
        row.get("correct", "").strip().casefold() == "true" for row in rows
    )
    return correct_count / len(rows) * 100


def create_internal_external_plot(
    output_path: str | Path = VALIDATION_OUTPUT_PATH,
    internal_metrics_path: Path = INTERNAL_METRICS_PATH,
    external_results_path: Path = EXTERNAL_RESULTS_PATH,
) -> Path:
    """Compare l'accuracy SVM du test interne et du lot externe disponible."""
    internal_accuracy = _read_internal_svm_accuracy(Path(internal_metrics_path))
    external_accuracy = _read_external_accuracy(Path(external_results_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = (
        "Internal test\n(6 classes)",
        "KTH-TIPS2-b, unseen sample d\n(aluminium + cotton; n=60)",
    )
    values = (internal_accuracy, external_accuracy)
    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, values, color=("steelblue", "darkorange"), width=0.58)
    axis.set_title("Internal vs External SVM Accuracy")
    axis.set_xlabel("Evaluation dataset")
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 105)
    axis.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=4)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Graphique interne/externe enregistré dans : {output_path.resolve()}")
    return output_path


if __name__ == "__main__":
    create_comparison_plot()
    create_internal_external_plot()
