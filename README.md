# Classification de textures avec LBP

Reconnaître un matériau à partir d'une photo de sa surface, avec le descripteur **LBP** (Local Binary Patterns) et un classifieur **SVM**, sans deep learning.

## Comment ça marche

```mermaid
flowchart LR
    A[Image] --> B[Niveaux de gris<br/>128 × 128]
    B --> C[Histogramme LBP<br/>26 valeurs]
    C --> D[Normalisation]
    D --> E[SVM]
    E --> F[Classe + confiance]
```

LBP compare chaque pixel à ses 24 voisins sur un cercle de rayon 3 : 1 si le voisin est au moins aussi clair, 0 sinon. L'histogramme de ces motifs résume la texture en 26 valeurs.

## Données

1 785 images uniques dans `dataset/raw/`, un dossier par classe (72 copies exactes sont ignorées automatiquement) :

| Classe | Matériau | Images |
|---|---|---:|
| `KTH_aluminium_foil` | Aluminium | 432 |
| `KTH_cork` | Liège | 432 |
| `KTH_cotton` | Coton | 441 |
| `Kyberge_blanket1` | Couverture | 160 |
| `Kyberge_grass1` | Herbe | 160 |
| `Kyberge_stone1` | Pierre | 160 |

## Résultats

| Modèle | Découpage aléatoire 80/20 | Échantillons jamais vus |
|---|---:|---:|
| **SVM** | 99,16 % | **95,35 %** |
| Random Forest | 96,92 % | 90,92 % |
| KNN | 96,08 % | 90,98 % |

- **Découpage aléatoire** : des photos du même morceau de matériau sont à la fois dans l'entraînement et dans le test. Le score est donc optimiste.
- **Échantillons jamais vus** : chaque matériau KTH a été photographié sur quatre morceaux (a, b, c, d). On en réserve un entier pour le test, à tour de rôle. C'est le résultat de référence.
- **Test supplémentaire** : 51 images correctes sur 60 (85 %) sur des images KTH-TIPS2-b de l'échantillon d, avec un SVM entraîné sans cet échantillon (coton 30/30, aluminium 21/30).

### Limites

- Les classes Kyberge n'ont qu'un échantillon chacune : leur bon score ne prouve pas la généralisation.
- Les performances sur des photos ordinaires n'ont pas été mesurées.
- Le modèle choisit toujours l'une des six classes, même si l'image n'en fait pas partie.

## Utilisation

```bash
pip install -r requirements.txt

python -m src.create_features_dataset        # 1. calcule les histogrammes LBP
python -m src.train                          # 2. entraîne les trois modèles
python -m src.evaluate                       # 3. découpage aléatoire
python -m src.evaluate_by_sample             # 4. échantillons jamais vus
```

Lancer l'application, ou classer une image en ligne de commande :

```bash
python -m src.app
python -m src.predict images_demo/KTH_cork_71.jpg
```

Test supplémentaire (facultatif) :

```bash
python -m src.prepare_kth_tips2b_external
python -m src.test_external
```

## Organisation du code

| Fichier | Rôle |
|---|---|
| `src/preprocessing.py` | Charge les images, gris, 128 × 128 |
| `src/lbp_features.py` | Calcule l'histogramme LBP |
| `src/create_features_dataset.py` | Applique LBP à tout le dataset |
| `src/train.py` | Entraîne SVM, Random Forest et KNN |
| `src/evaluate.py` | Scores sur le découpage aléatoire |
| `src/sample_groups.py` | Retrouve l'échantillon (a, b, c, d) de chaque image |
| `src/evaluate_by_sample.py` | Scores sur des échantillons jamais vus |
| `src/prepare_kth_tips2b_external.py`, `src/test_external.py` | Test supplémentaire |
| `src/predict.py` | Classe une image |
| `src/app.py` | Interface web Gradio |

`images_demo/` contient 30 images du lot de test pour la démonstration.
