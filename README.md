# Texture Classification using LBP and GLCM

## Overview

Projet de classification automatique de textures basé sur des descripteurs visuels classiques (LBP et GLCM) et des modèles Machine Learning. Le pipeline combine l'extraction de motifs locaux et de statistiques de co-occurrence, puis compare plusieurs classifieurs classiques.

## Dataset

- **6 classes** ;
- **1 857 images** ;
- classes :

```text
KTH_aluminium_foil
KTH_cork
KTH_cotton
Kyberge_blanket1
Kyberge_grass1
Kyberge_stone1
```

Les images utilisées par le pipeline sont organisées sous `dataset/raw/`, avec un dossier par classe.

## Methodology

Le prétraitement convertit l'image en niveaux de gris et la redimensionne à 128 × 128 pixels. Deux familles de caractéristiques sont ensuite extraites : l'histogramme uniforme LBP (26 valeurs) et les propriétés GLCM (48 valeurs). Leur fusion forme un vecteur de 74 caractéristiques.

```mermaid
flowchart TD
    A[Image] --> B[Preprocessing<br/>grayscale, 128 × 128]
    B --> C[LBP Features<br/>26 features]
    B --> D[GLCM Features<br/>48 features]
    C --> E[Feature Fusion<br/>74 features]
    D --> E
    E --> F[StandardScaler]
    F --> G[SVM Classification]
```

Les expériences évaluent également Random Forest et KNN. Aucun modèle de deep learning n'est utilisé.

## Experiments

### Comparaison des descripteurs

| Features | Accuracy |
|---|---:|
| LBP | 98.66% |
| LBP + GLCM | 99.19% |

### Comparaison des modèles avec LBP + GLCM

| Model | Accuracy |
|---|---:|
| SVM | 99.19% |
| Random Forest | 97.85% |
| KNN | 97.58% |

Le graphique de comparaison des caractéristiques est sauvegardé dans `results/figures/lbp_vs_lbp_glcm_comparison.png`.

### Overfitting analysis

- **Train accuracy** : 99.93% ;
- **Test accuracy** : 99.19% ;
- **Cross-validation mean (5 folds)** : 99.73%.

Le faible écart entre les accuracies train et test, associé à une moyenne de validation croisée élevée, est cohérent avec une bonne généralisation sur ces évaluations. Ces résultats restent liés au dataset et au protocole de séparation utilisés.

### External validation

An additional evaluation was performed on 60 images from the available KTH-TIPS2-b subset:

- 30 `aluminium_foil` images;
- 30 `cotton` images;
- 58 correct predictions and 2 errors;
- external accuracy: **96.67%**.

The downloaded subset did not contain an image folder for `cork`, so this external result covers only two of the six model classes. It must not be interpreted as a six-class external accuracy or compared directly with the six-class internal test score. The available images for these two materials are all from `sample_d`; they cover multiple scale/illumination settings but not multiple independent material samples. Interpret the score accordingly. The external images are copied into `dataset/external_test/` with a `kth_tips2b_` filename prefix; the external evaluation script uses that tagged batch when present.

| Evaluation | Classes | Images | Accuracy |
|---|---|---:|---:|
| Internal SVM test, LBP + GLCM | 6 | 372 | 99.19% |
| External KTH-TIPS2-b SVM test | 2 (aluminium foil, cotton) | 60 | 96.67% |

The internal/external comparison figure is saved to `results/figures/internal_vs_external_comparison.png`. The feature comparison remains available at `results/figures/lbp_vs_lbp_glcm_comparison.png`.

## Installation

Depuis la racine du projet, installer les dépendances :

```bash
pip install -r requirements.txt
```

## Exécution

### Pipeline d'entraînement et d'évaluation

```bash
python -m src.create_features_dataset
python -m src.train
python -m src.evaluate
```

### Comparaison graphique LBP / LBP + GLCM

```bash
python -m src.plot_feature_comparison
```

This command generates both feature and internal/external comparison figures. The external comparison uses `results/metrics/metrics.csv` and `results/metrics/external_test_results.csv`.

### Préparation et évaluation externe KTH-TIPS2-b

```bash
python -m src.prepare_kth_tips2b_external
python -m src.test_external
```

### Interface de prédiction Gradio

Après avoir entraîné le modèle SVM LBP + GLCM :

```bash
python -m src.app
```

L'interface permet d'importer une image et affiche la classe prédite ainsi que la probabilité associée par le SVM.

## Project structure

```text
Texture-Classification-LBP/
├── dataset/
│   ├── raw/                         # Les 6 classes utilisées par le pipeline
│   └── raw_original/                # Dataset complet conservé séparément
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── preprocessing.py
│   ├── lbp_features.py
│   ├── glcm_features.py
│   ├── create_features_dataset.py
│   ├── create_lbp_dataset.py        # Branche expérimentale LBP seul
│   ├── prepare_kth_tips2b_external.py # Sélection du lot externe KTH-TIPS2-b
│   ├── test_external.py
│   ├── train.py
│   ├── train_lbp.py                 # Entraînement expérimental LBP seul
│   ├── evaluate.py
│   ├── plot_feature_comparison.py
│   └── app.py                       # Interface Gradio
├── models/                          # Modèles SVM, Random Forest, KNN et scalers
├── results/
│   ├── features/
│   ├── figures/
│   └── metrics/
├── requirements.txt
├── README.md
└── .gitignore
```
