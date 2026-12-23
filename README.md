# Resume Screening Assistant

Classe des CV par rapport à une offre d'emploi et prédit leur domaine métier. Le projet couvre tout le
cycle : nettoyage NLP, sélection rigoureuse du meilleur modèle, évaluation du classement contre une référence
BM25, artefacts versionnés, API FastAPI, interface web, tests, CI et Docker.

> Le score aide une revue humaine ; il ne décide jamais d'une embauche. Les e-mails, URL et numéros de
> téléphone sont retirés du texte avant tout calcul.

**Auteurs** : Hamza El Mandouri, Zakariya Kalakhy.

## Captures

**Recherche dans le corpus** : une offre de développeur Python, les 5 meilleurs CV parmi 2 481. Chaque carte
montre le score, le détail des signaux, les compétences trouvées (vert) et manquantes (orange).

![Classement dans le corpus](docs/screenshots/02_classement_corpus.png)

**Envoi de fichiers** : une offre de chef de cuisine contre les 5 CV d'exemple de `data/samples/`. La catégorie
prédite n'est affichée que si le classifieur est assez sûr de lui (≥ 30 %).

![Classement de fichiers envoyés](docs/screenshots/03_classement_fichiers.png)

<details>
<summary>Accueil, documentation Swagger et matrice de confusion</summary>

![Accueil](docs/screenshots/01_accueil.png)

![Swagger](docs/screenshots/04_swagger.png)

![Matrice de confusion du classifieur sur le test](docs/figures/confusion_matrix.png)

</details>

## Résultats mesurés

Tous les chiffres viennent de `python -m train`, qui écrit [docs/results.md](docs/results.md) (tableaux complets,
rapport des 24 classes, matrice de confusion) et `data/models/classifier_meta.json`. Aucun n'est saisi à la main.

**Classification en 24 catégories**, sur 497 CV de test jamais vus (2 481 CV au total) :

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| **Ensemble retenu** (TF-IDF 1-3 grammes + SMOTE + vote LR / LightGBM / Random Forest) | **81,5 %** | **0,790** |
| Référence : régression logistique seule | 61,4 % | 0,531 |

L'écart est significatif (test de McNemar, p < 0,0001 : 102 CV mieux classés contre 2). En validation croisée
à 5 plis, l'ensemble obtient 77,7 % ± 1,8 d'accuracy, devant les 10 autres candidats (meilleur suivant :
TF-IDF + Sentence-BERT + SVM, 68,5 %). SMOTE n'apporte rien par rapport à `class_weight='balanced'`
(F1 macro 0,587 contre 0,588). Relus depuis leurs PDF d'origine, les CV de test reçoivent exactement les mêmes
prédictions (100 % d'accord).

**Classement**, sur 30 offres et les 497 CV de test :

| Système | P@5 | nDCG@10 | MAP |
|---|---:|---:|---:|
| BM25 (référence) | 0,580 | 0,602 | 0,419 |
| Sentence-BERT seul | 0,620 | 0,634 | 0,473 |
| **Mélange retenu** (BM25 0,1 + TF-IDF 0,4 + compétences 0,1 + SBERT 0,4) | **0,620** | **0,651** | **0,501** |
| Mélange avec le signal catégorie (SBERT 0,4 + catégorie 0,6) | 0,813 | 0,841 | 0,760 |

Le mélange retenu bat BM25 de 0,049 point de nDCG@10 (IC 95 % [+0,021 ; +0,079], meilleur sur 20 offres, moins
bon sur 8).

Le mélange avec le signal catégorie obtient de meilleurs chiffres, mais il n'est **pas** servi en production, pour
deux raisons :
1. les jugements sont posés au niveau de la catégorie, donc ils favorisent mécaniquement ce signal ;
2. le classifieur généralise mal hors du dataset : sur une offre courte ou un CV d'une autre source, sa probabilité
   maximale tombe vers 0,1 et sa prédiction est souvent fausse.

Il deviendra utilisable avec des jugements CV par CV (`data/judgments/qrels.csv`) : `python -m train` choisit
alors automatiquement le mélange complet.

L'ancien README annonçait « ~85 % » et l'ancien `classifier_meta.json` 72,7 % : ce chiffre était mesuré après
un SMOTE appliqué **avant** le découpage train/test, donc sur un test contenant des CV synthétiques fabriqués
à partir des CV d'entraînement. Le même modèle (`legacy_ensemble` : TF-IDF 1-3 grammes, SMOTE, vote LR +
LightGBM + Random Forest), ré-évalué sans fuite, reste le meilleur des 11 candidats : la méthode d'évaluation
était fausse, mais l'architecture du modèle était bonne.

## Démarrage rapide

```bash
python -m venv .venv
# Windows : .venv\Scripts\Activate.ps1     Linux/macOS : source .venv/bin/activate
pip install -r requirements-dev.txt

# 1. Données : télécharger Resume.csv (Kaggle) dans data/  -> voir docs/DATA.md
# 2. Entraîner, évaluer, publier les modèles et le rapport (durée mesurée dans docs/results.md)
python -m train
python -m train --fast --no-embeddings      # variante rapide (sans embeddings ni modèle coûteux)

# 3. Lancer l'API + l'interface
python -m uvicorn app.main:app --reload   # "python -m" garantit le Python du .venv
```

Puis ouvrir <http://localhost:8000> (interface), <http://localhost:8000/docs> (Swagger) et
<http://localhost:8000/metrics> (Prometheus).

### Docker

```bash
python -m train                 # produit data/models/ (monté en lecture seule dans le conteneur)
docker compose up --build -d
docker compose ps               # la colonne STATUS passe à "healthy"
```

L'image embarque les poids Sentence-BERT et tourne hors ligne, en utilisateur non-root, avec un healthcheck sur
`/api/v1/health`.

## API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/v1/health` | sonde de vie |
| GET | `/api/v1/ready` | modèles chargés ? taille du corpus indexé |
| GET | `/api/v1/model` | versions, métriques, poids du mélange |
| POST | `/api/v1/classify` | `{"text": ...}` : catégorie + 3 meilleures probabilités |
| POST | `/api/v1/rank` | `{"job_description", "resumes": [{id, text}], "top_k"}` ; `resumes` vide = recherche dans le corpus |
| POST | `/api/v1/rank/files` | formulaire multipart : offre + fichiers PDF, DOCX, TXT ou HTML |
| GET | `/metrics` | métriques Prometheus (requêtes, durées par opération) |

Chaque résultat donne le score final, le détail normalisé de chaque signal, les compétences trouvées et
manquantes, la catégorie prédite et un extrait. Sans modèle entraîné, l'API démarre en mode dégradé : le classement
BM25 + TF-IDF des CV envoyés fonctionne, `/classify` répond 503.

```bash
curl -s localhost:8000/api/v1/rank -H "Content-Type: application/json" \
  -d '{"job_description": "Python backend developer: FastAPI, SQL, Docker, Kubernetes, AWS", "top_k": 3}'
```

## Comment ça marche

**Classification (24 catégories).** Découpage stratifié 80/20 ; validation croisée stratifiée à 5 plis sur
les 80 % pour comparer 11 modèles (régression logistique seule comme référence, `class_weight='balanced'`,
SMOTE dans un pipeline `imblearn`, SVM, Naive Bayes, n-grammes de caractères, Sentence-BERT, ensembles, et
l'ancien modèle). Le meilleur F1 macro gagne ; il est mesuré une seule fois sur les 20 % de test, comparé à la
référence par un test de McNemar, puis ré-entraîné sur tout le corpus pour la production. Nettoyage, TF-IDF et
SMOTE sont des étapes du pipeline scikit-learn : ils sont ré-appris dans chaque pli et persistés avec le modèle,
donc l'API nettoie exactement comme l'entraînement.

**Classement.** Cinq signaux, normalisés puis pondérés : BM25, cosinus TF-IDF, Sentence-BERT (MiniLM, CV découpé
en morceaux puis moyenné), couverture des compétences requises (taxonomie de 309 compétences), et probabilité
que l'offre et le CV soient du même domaine (classifieur). Les poids sont cherchés sur une grille de 1 001
combinaisons, sur un jeu de validation, et la mesure finale porte sur les CV de test, jamais vus.

**Jugements de pertinence.** 30 offres rédigées pour le projet (`data/job_offers.json`), jugées au niveau de
la catégorie (2 = domaine cible, 1 = domaine voisin). C'est une approximation : `data/judgments/qrels.csv`
permet d'ajouter des jugements recruteur CV par CV, qui priment automatiquement.

**Robustesse.** Les CV de test sont relus depuis leurs PDF d'origine et classés à nouveau, pour vérifier que
l'envoi d'un vrai fichier donne le même résultat que le texte du CSV.

## Concepts mis en œuvre

| Concept | Où |
|---|---|
| POO : héritage, classes abstraites, polymorphisme | `ModelSpec` et ses 11 sous-classes ([classifiers.py](app/ml/classifiers.py)), `Scorer` ([scorers.py](app/ranking/scorers.py)), `DocumentReader` ([readers.py](app/nlp/readers.py)), `TextCleaner`, `Normalizer` |
| Enregistrement automatique des sous-classes | `__init_subclass__` + `Registry[T]` générique ([registry.py](app/core/registry.py)) |
| Surcharge d'opérateurs | `0.6 * BM25Scorer() + 0.4 * TfidfScorer()`, `Lowercaser() \| ShortTokenFilter()` |
| Descripteurs, protocoles, dataclasses figées, `Sequence` | `Bounded` ([descriptors.py](app/core/descriptors.py)), `SupportsPredictProba`, `ResumeDataset` |
| Programmation fonctionnelle | `functools.reduce` pour composer le nettoyage, `map`/`filter`, métriques IR pures ([metrics.py](app/ranking/metrics.py)), générateurs (`weight_grid`, `chunk_words`) |
| Décorateurs | `@timed` (sync et async, histogramme Prometheus), `@retry` avec backoff, `@require_fitted` ([decorators.py](app/core/decorators.py)) |
| Concurrence | `ThreadPoolExecutor` pour les signaux de classement et la lecture des PDF, `asyncio.gather` + `to_thread` pour les fichiers envoyés, `run_in_threadpool` dans l'API, validation croisée multi-processus |
| NLP | nettoyage, TF-IDF mots et caractères, BM25 implémenté en matrices creuses, Sentence-BERT, extraction de compétences |
| FastAPI | schémas Pydantic v2 validés, injection de dépendances, gestion d'erreurs, lifespan, fichiers statiques |
| MLOps | artefacts versionnés avec empreintes SHA-256 et métadonnées (commit git, versions, données), rapport généré, cache d'embeddings, CI (ruff + pytest + build Docker), healthcheck, métriques Prometheus |

## Structure

```text
app/
  core/        configuration, registre générique, décorateurs, descripteurs, logs
  nlp/         nettoyage composable, compétences, lecteurs PDF/DOCX/TXT/HTML
  data/        chargement et validation du dataset, offres et jugements
  ml/          embeddings, modèles candidats, évaluation, artefacts, pipeline d'entraînement, rapport
  ranking/     scoreurs, index, métriques IR, évaluation et expérience de classement
  services/    façade ScreeningService (utilisée par l'API)
  api/         routes et schémas FastAPI
  main.py      fabrique de l'application
train.py              python -m train
build_index.py        python -m build_index (autres poids de classement, sans ré-entraîner)
evaluate_ranking.py   python -m evaluate_ranking
frontend/index.html   interface web
data/                 job_offers.json, samples/, judgments/ (le dataset Kaggle n'est pas versionné)
docs/                 results.md (généré), DATA.md
tests/                57 tests, données synthétiques, sans réseau
```

## Qualité

```bash
ruff check . && ruff format --check .
pytest          # couverture minimale exigée : 80 %
```

La CI GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) lance ruff, pytest (Python 3.11 et
3.12) et la construction de l'image Docker.

## Limites

- Les catégories Kaggle se recouvrent (FINANCE / ACCOUNTANT / BANKING, SALES / BUSINESS-DEVELOPMENT…) : le plafond
  d'accuracy vient en partie des étiquettes elles-mêmes.
- Le classifieur (81,5 % sur les CV Kaggle) généralise mal aux offres courtes et aux CV d'autres sources : sa
  catégorie est affichée à titre indicatif mais n'entre pas dans le score.
- Les jugements de classement sont au niveau de la catégorie ; des jugements de recruteurs CV par CV sont la
  prochaine étape.
- Dataset anglophone : les offres et CV en français sont moins bien traités.
