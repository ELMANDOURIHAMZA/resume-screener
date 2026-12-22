# Données

Le dataset n'est pas versionné dans le dépôt (licence Kaggle et taille : 56 Mo de CSV et 2 484 PDF).

## 1. Télécharger le dataset Kaggle

Source : **Resume Dataset** de Snehaan Bhawal, <https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset>.

Avec l'interface web : bouton *Download*, puis dézipper l'archive. Avec l'API Kaggle :

```bash
pip install kaggle            # nécessite ~/.kaggle/kaggle.json (Account > Create New API Token)
kaggle datasets download -d snehaanbhawal/resume-dataset -p downloads
unzip downloads/resume-dataset.zip -d downloads/resume-dataset
```

L'archive contient :

| Chemin dans l'archive | Contenu | Où le placer |
|---|---|---|
| `Resume/Resume.csv` | 2 484 CV : `ID`, `Resume_str` (texte), `Resume_html` (même CV en HTML), `Category` (24 catégories) | `data/Resume.csv` |
| `data/data/<CATÉGORIE>/<ID>.pdf` | Les mêmes 2 484 CV au format PDF original | `data/pdf/<CATÉGORIE>/<ID>.pdf` |

```bash
cp downloads/resume-dataset/Resume/Resume.csv data/Resume.csv
mkdir -p data/pdf && cp -r downloads/resume-dataset/data/data/* data/pdf/
```

Sous Windows (PowerShell) :

```powershell
Copy-Item downloads\resume-dataset\Resume\Resume.csv data\Resume.csv
New-Item -ItemType Directory -Force data\pdf | Out-Null
Copy-Item -Recurse downloads\resume-dataset\data\data\* data\pdf\
```

Les chemins se changent par variables d'environnement : `RS_DATASET_PATH`, `RS_PDF_DIR`.

## 2. Comment chaque partie est utilisée

- **`Resume_str`** : texte d'entraînement et d'indexation. Normalisé (espaces), CV < 100 caractères écartés,
  doublons de texte supprimés (le rapport de chargement est écrit dans `docs/results.md`).
- **`Resume_html`** : utilisé en secours quand `Resume_str` est vide ou trop court (extraction du texte HTML).
- **`Category`** : étiquette du classifieur (mise en majuscules) et base des jugements de pertinence du classement.
- **PDF** : test de robustesse. Les CV du jeu de test sont relus depuis leur PDF (PyMuPDF) et classés par le
  modèle, pour vérifier qu'un vrai fichier envoyé à l'API est traité aussi bien que le texte du CSV.

## 3. Offres d'emploi et jugements

- `data/job_offers.json` : 30 offres de référence rédigées pour le projet, au moins une par catégorie.
  Chaque offre porte des jugements au niveau de la catégorie : `2` = domaine cible, `1` = domaine voisin.
- `data/judgments/qrels.csv` (facultatif) : jugements CV par CV, au format de `qrels.example.csv`
  (`offer_id,resume_id,relevance`, notes 0 à 2). S'il existe, il remplace le jugement par catégorie pour
  chaque paire notée. C'est la manière d'ajouter des jugements de recruteurs sans toucher au code.

## 4. Fichiers générés (non versionnés)

| Chemin | Produit par |
|---|---|
| `data/models/category_classifier/<version>/` | `python -m train` (modèle + `metadata.json`) |
| `data/models/ranking_index/<version>/` | `python -m train` (scoreurs + corpus encodé) |
| `data/models/classifier_meta.json`, `ranking_config.json` | `python -m train` (résumé de la dernière version) |
| `data/cache/embeddings_*.npz` | cache des vecteurs Sentence-BERT |
| `docs/results.md`, `docs/figures/` | `python -m train` |
