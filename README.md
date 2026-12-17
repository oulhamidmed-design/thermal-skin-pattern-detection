# Détection de motifs cutanés par imagerie thermique

![CI](https://github.com/oulhamidmed-design/thermal-skin-pattern-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8)
![AWS](https://img.shields.io/badge/training-AWS%20SageMaker-FF9900)

Classification automatique de thermogrammes de la peau en 4 motifs — **normal**, **hotspot** (zone chaude localisée, ex. inflammation), **coldspot** (zone froide, ex. mauvaise perfusion), **asymmetric** (un côté plus chaud que l'autre) — avec un prétraitement OpenCV, un CNN PyTorch, des métriques mesurables et une carte **Grad-CAM** qui montre où le modèle a regardé.

Objectif : **aider au tri** (pas de diagnostic) en repérant automatiquement les thermogrammes atypiques.

![Exemples](docs/figures/samples.png)

> **Données synthétiques.** Les jeux de thermographie médicale sont rares et soumis à autorisation. Le projet fournit un générateur de thermogrammes **annotés** qui reproduit la physique utile (peau 30-34 °C, pièce 22 °C, gradients, veines, zones chaudes bénignes, bruit capteur de 0,05 à 0,12 °C) et des anomalies volontairement subtiles (dès 0,6 °C). Les résultats ci-dessous portent sur ces données : ce **ne sont pas** des performances cliniques. Le pipeline accepte un vrai jeu au même format (PNG 16 bits en centièmes de °C + `labels.csv`).

## Pipeline

| Étape | Fichier | Détail |
|---|---|---|
| Données | `src/thermal/synth.py` | 2 400 thermogrammes (600 par classe), PNG 16 bits radiométriques, boîtes annotées pour les anomalies locales |
| Prétraitement | `src/thermal/preprocessing.py` | filtre bilatéral → segmentation de la peau (Otsu + morphologie + plus grande composante) → ΔT par rapport à la médiane de la peau → carte d'asymétrie gauche/droite → 128×128 |
| Modèle | `src/thermal/model.py` | CNN de 4 blocs (conv-BN-ReLU ×2 + maxpool), moyenne globale, dropout — 294 516 paramètres |
| Entraînement | `src/thermal/train.py` | découpage stratifié 70/15/15, augmentations, perte pondérée par classe, AdamW + cosinus, early stopping sur le F1 macro de validation |
| Évaluation | `src/thermal/evaluate.py` | accuracy, précision, rappel, F1 (macro et par classe), vue « anormal contre normal », matrice de confusion, courbes |
| Explicabilité | `src/thermal/gradcam.py` | Grad-CAM sur le dernier bloc convolutif |
| Cloud | `sagemaker/launch.py` | entraînement sur AWS SageMaker (GPU T4, instances spot), même script qu'en local |
| API | `api/main.py` | `POST /predict` : classe, probabilités et carte Grad-CAM |

![Prétraitement](docs/figures/preprocessing.png)

Le réseau reçoit 3 canaux : **ΔT** (écart à la médiane de la peau : indépendant de la température de la pièce et de la personne), **masque** de la peau, et **asymétrie** (ΔT moins son miroir). Ce dernier canal reproduit ce que fait un clinicien : comparer les deux côtés du corps.

## Résultats (jeu de test : 360 images jamais vues)

| Métrique | Valeur |
|---|---|
| Accuracy | **95,8 %** |
| F1 macro | **0,959** |
| Précision macro / rappel macro | 0,964 / 0,958 |
| Anormal contre normal : précision / rappel | **100 % / 94,4 %** |

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| normal | 0,857 | 1,000 | 0,923 |
| hotspot | 1,000 | 0,867 | 0,929 |
| coldspot | 1,000 | 0,967 | 0,983 |
| asymmetric | 1,000 | 1,000 | 1,000 |

<p float="left">
  <img src="runs/local/confusion_matrix.png" width="40%">
  <img src="runs/local/training_curves.png" width="58%">
</p>

**Lecture des erreurs.** Le modèle ne fait aucune fausse alerte, mais il manque 15 anomalies sur 270. Les 12 zones chaudes manquées sont les plus faibles : écart médian de **0,91 °C** au reste de la peau, contre 1,81 °C pour celles qui sont détectées (elles ressemblent aux zones chaudes bénignes). Les 3 zones froides manquées ne sont pas faibles (3,6 °C) mais **au bord de la peau** : seuls 73 % de leur boîte sont sur la peau, contre 97 % pour les zones froides détectées. Pour un outil de dépistage, c'est l'erreur la plus coûteuse : en production, on abaisserait le seuil de la classe « normal » pour gagner en rappel, quitte à accepter quelques fausses alertes.

### Grad-CAM

![Grad-CAM](docs/figures/gradcam.png)

Sur la zone chaude, la carte tombe sur la boîte annotée. L'exemple de zone froide, situé au bord de la peau, est manqué : l'anomalie est à moitié coupée par le contour. Sur certains cas normaux, le modèle regarde aussi les bords de l'image : une piste d'amélioration est de masquer complètement le fond avant le réseau.

## Démarrage

```bash
make install          # virtualenv + dépendances (PyTorch CPU)
make data             # 2 400 thermogrammes synthétiques annotés
make train            # ~15 min sur 8 cœurs CPU → runs/local (modèle, métriques, figures)
make figures          # exemples, prétraitement, Grad-CAM
make serve            # API sur http://localhost:8000/docs
make test             # 11 tests
```

### Entraînement sur AWS SageMaker

```bash
make sagemaker BUCKET=mon-bucket ROLE=arn:aws:iam::123456789012:role/SageMakerRole
```

`sagemaker/launch.py` (SDK SageMaker v3, `ModelTrainer`) démarre une instance `ml.g4dn.xlarge` (GPU NVIDIA T4) avec l'image officielle PyTorch 2.8, copie le dataset depuis S3, lance **le même** `python -m thermal.train` qu'en local (chemins lus dans `SM_CHANNEL_TRAINING` et `SM_MODEL_DIR`) et renvoie le modèle et les métriques sur S3. `--spot` réduit le coût d'environ 70 %.

## Qualité

* 11 tests : conversion PNG 16 bits, génération, segmentation, ΔT, canal d'asymétrie, forme du tenseur, CNN, Grad-CAM, descente de la perte, API de prédiction.
* CI GitHub Actions : lint, tests et **mini-entraînement de bout en bout** (2 époques sur 160 images).
* Reproductible : graines fixées, découpage stratifié, meilleur modèle choisi sur la validation, test utilisé une seule fois.

## Limites et pistes

* Valider sur un vrai jeu (ex. thermogrammes plantaires de patients diabétiques) avec un découpage **par patient** pour éviter les fuites de données.
* Calibrer les probabilités et choisir le seuil selon le coût des erreurs (rappel prioritaire).
* Les boîtes sont annotées : passer à la **segmentation** (U-Net) pour localiser l'anomalie.
* Un usage clinique relèverait de la réglementation des dispositifs médicaux.
