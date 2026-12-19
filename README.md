# Texture Classification using LBP and GLCM

## Overview

Projet de classification automatique de textures basé sur des descripteurs visuels classiques (LBP et GLCM) et des modèles Machine Learning. Le pipeline combine l'extraction de motifs locaux et de statistiques de co-occurrence, puis compare plusieurs classifieurs classiques.

## Dataset

- **6 classes** ;
- **1 857 fichiers**, dont 72 copies exactes dans `KTH_cotton` ; le pipeline les ignore et utilise **1 785 images uniques** ;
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

### 1. Découpage aléatoire 80/20

1 428 images d'entraînement et 357 de test, avec LBP + GLCM :

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| SVM | 98.88% | 98.92% |
| Random Forest | 97.76% | 98.31% |
| KNN | 96.36% | 96.06% |

Pour le SVM : accuracy d'entraînement de 99.93 %, validation croisée à 5 plis de 99.78 %. Avec LBP seul, le SVM obtient 99.16 % : sur ce découpage, les deux descripteurs sont à une image d'écart.

Ce protocole est optimiste, car des photos d'un même échantillon physique se trouvent à la fois dans l'entraînement et dans le test.

### 2. Échantillons jamais vus

Chaque matériau KTH a été photographié sur quatre échantillons physiques (a, b, c, d). La validation croisée réserve à chaque pli un échantillon entier pour le test. C'est le résultat de référence du projet.

| Features | SVM | Random Forest | KNN |
|---|---:|---:|---:|
| LBP | 95.35% | 90.92% | 90.98% |
| LBP + GLCM | **97.59%** | 96.36% | 93.45% |

L'ajout des GLCM améliore donc les trois modèles. Avec le SVM LBP + GLCM, la classe la plus difficile est `KTH_cotton` (rappel de 92.06 %).

L'appartenance aux échantillons est déduite de la numérotation des fichiers (blocs de 108 images, voir `src/sample_groups.py`).

### 3. Images KTH-TIPS2-b supplémentaires

60 images (30 `aluminium_foil`, 30 `cotton`) absentes de `dataset/raw`, mais montrant l'échantillon d, qui y figure. Le SVM évalué est donc réentraîné sans cet échantillon : **56 images correctes sur 60 (93.33 %)**. Ce score ne couvre que deux classes sur six et un seul échantillon par classe.

### Limites

- Les classes Kyberge ne contiennent qu'un échantillon chacune : leurs scores de 100 % ne mesurent pas la généralisation à une autre pierre, herbe ou couverture.
- Toutes les images proviennent de bases de laboratoire ; les performances sur des photos ordinaires n'ont pas été mesurées.
- Le modèle choisit toujours l'une des six classes, même pour une image qui n'en fait pas partie, parfois avec une confiance élevée.

## Installation

Depuis la racine du projet, installer les dépendances :

```bash
pip install -r requirements.txt
```

## Exécution

Lancer les commandes dans cet ordre :

```bash
python -m src.create_features_dataset        # features LBP + GLCM (environ 2 minutes)
python -m src.train                          # entraîne SVM, Random Forest et KNN
python -m src.evaluate                       # découpage aléatoire
python -m src.evaluate_by_sample             # échantillons jamais vus
python -m src.create_lbp_dataset             # features LBP seul
python -m src.train_lbp                      # SVM avec LBP seul
python -m src.prepare_kth_tips2b_external    # copie les images supplémentaires
python -m src.test_external                  # évaluation sur ces images
python -m src.plot_feature_comparison        # figures de comparaison
```

Les scores sont écrits dans `results/metrics/` et les figures dans `results/figures/`.

### Prédire une image en ligne de commande

```bash
python -m src.predict chemin/vers/image.jpg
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
│   └── external_test/               # Images KTH-TIPS2-b supplémentaires
├── images_demo/                     # 30 images du lot de test pour la démonstration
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
│   ├── evaluate_by_sample.py        # Évaluation sur échantillons jamais vus
│   ├── sample_groups.py             # Échantillon physique de chaque image
│   ├── predict.py                   # Prédiction en ligne de commande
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
