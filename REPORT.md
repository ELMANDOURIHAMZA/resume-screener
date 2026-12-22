# Rapport de projet : Resume Screening Assistant

**Auteurs** : Hamza El Mandouri, Zakariya Kalakhy.
**Sujet** : classer des CV par rapport à une offre d'emploi par similarité textuelle et apprentissage
automatique, et servir le résultat par une API.
**Concepts demandés** : POO, NLP, FastAPI, programmation fonctionnelle, décorateurs, concurrence, MLOps.

Tous les chiffres de ce rapport sont produits par `python -m train` et détaillés dans
[docs/results.md](docs/results.md).

## 1. Problème et données

Deux tâches :

1. **Classification** : prédire le domaine d'un CV parmi 24 catégories.
2. **Classement** : pour une offre, ordonner les CV du plus au moins pertinent, avec une explication.

Données : le *Resume Dataset* de Kaggle (voir [docs/DATA.md](docs/DATA.md)), utilisé en entier.

- `Resume.csv` : 2 484 CV. Après validation, 2 481 sont gardés (1 texte trop court, 2 doublons).
  La colonne `Resume_html` sert de secours si le texte est vide.
- Les 2 484 PDF d'origine : servent à vérifier que l'API traite un vrai fichier comme le texte du CSV.
- Classes déséquilibrées : de 120 CV (INFORMATION-TECHNOLOGY) à 22 (BPO).
- 30 offres d'emploi rédigées pour le projet ([data/job_offers.json](data/job_offers.json)) et 5 CV fictifs
  ([data/samples/](data/samples/)) pour la démonstration.

## 2. Corrections par rapport à la première version

| Problème de la version 1 | Correction |
|---|---|
| SMOTE appliqué avant le découpage train/test : le test contenait des CV synthétiques créés à partir du train, donc l'accuracy annoncée (72,7 %, « ~85 % » dans le README) n'était pas mesurée correctement | SMOTE et TF-IDF sont des étapes d'un pipeline `imblearn`, ré-appris dans chaque pli de validation croisée |
| Nettoyage du texte à l'entraînement mais pas dans l'API : le modèle recevait un texte différent en production | Le nettoyage est la première étape du modèle sauvegardé |
| Un seul modèle, pas de référence | 11 candidats comparés, dont une régression logistique seule comme référence |
| Classement jamais évalué | 30 offres, precision@k, nDCG@k, MAP, MRR, comparaison appariée à BM25 |
| Tests annoncés mais absents, pas de CI | 57 tests (94 % de couverture), CI GitHub Actions |
| Deux Dockerfiles, deux fichiers compose | Un Dockerfile multi-étapes, un compose, healthcheck |

## 3. Protocole expérimental

1. Découpage stratifié 80/20 (graine 42). Les 497 CV de test ne servent qu'une fois, à la fin.
2. Validation croisée stratifiée à 5 plis sur les 1 984 CV d'entraînement. Critère de choix : F1 macro,
   pour que les petites classes comme BPO comptent autant que les grandes.
3. Le meilleur modèle et la référence sont entraînés sur le train puis mesurés sur le test ; un test de
   McNemar vérifie que l'écart n'est pas dû au hasard.
4. Le modèle de production est ensuite ré-entraîné sur les 2 481 CV et sauvegardé avec ses métadonnées.

## 4. Résultats de classification

Validation croisée (moyenne sur 5 plis) :

| Modèle | F1 macro | Accuracy |
|---|---:|---:|
| **Ensemble TF-IDF 1-3 grammes + SMOTE + vote LR / LightGBM / Random Forest** | **0,729** | **77,7 %** |
| TF-IDF + Sentence-BERT + SVM | 0,644 | 68,5 % |
| TF-IDF + Sentence-BERT + régression logistique | 0,631 | 67,5 % |
| TF-IDF mots + caractères + SVM | 0,630 | 66,9 % |
| TF-IDF + SVM | 0,625 | 66,4 % |
| Sentence-BERT + régression logistique | 0,613 | 65,1 % |
| Vote LR / SVM / Naive Bayes | 0,610 | 65,7 % |
| TF-IDF + régression logistique, `class_weight='balanced'` | 0,588 | 64,5 % |
| TF-IDF + SMOTE + régression logistique | 0,587 | 64,6 % |
| TF-IDF + régression logistique seule (référence) | 0,526 | 60,8 % |
| TF-IDF + Complement Naive Bayes | 0,516 | 58,7 % |

Test (497 CV jamais vus) :

| Modèle | Accuracy | F1 macro | F1 pondéré |
|---|---:|---:|---:|
| Ensemble retenu | **81,5 %** | **0,790** | 0,809 |
| Référence | 61,4 % | 0,531 | 0,580 |

McNemar : 102 CV bien classés seulement par l'ensemble, 2 seulement par la référence, p < 0,0001.

Enseignements :

- **L'architecture d'origine était la bonne.** Ré-évaluée sans fuite, elle dépasse tous les autres candidats
  de 9 points. Le défaut de la version 1 était la méthode de mesure, pas le modèle.
- **SMOTE n'apporte rien** par rapport à une simple pondération des classes (0,587 contre 0,588).
- **Sentence-BERT aide les modèles linéaires** (+2 points de F1 combiné à TF-IDF) mais reste loin des arbres.
- **Erreurs** : surtout entre catégories qui se recouvrent (FINANCE → ACCOUNTANT : 6 cas) et sur les très petites
  classes (AUTOMOBILE : rappel 0,29 sur 7 CV ; BPO : 0,50 sur 4). Rapport par classe et matrice de confusion
  dans [docs/results.md](docs/results.md).
- **Robustesse** : les 497 CV de test relus depuis leurs PDF reçoivent exactement les mêmes prédictions.

## 5. Classement des CV

Cinq signaux, chacun normalisé entre 0 et 1 :

| Signal | Principe |
|---|---|
| `bm25` | Okapi BM25, implémenté en matrices creuses (référence classique de la recherche d'information) |
| `tfidf` | cosinus entre vecteurs TF-IDF |
| `sbert` | cosinus Sentence-BERT (MiniLM) ; un CV est découpé en morceaux de 180 mots dont on moyenne les vecteurs |
| `skills` | part des compétences exigées par l'offre présentes dans le CV (taxonomie de 309 compétences) |
| `category` | probabilité que l'offre et le CV soient du même domaine, d'après le classifieur |

Les poids sont choisis par recherche sur grille (1 001 combinaisons) sur un jeu de validation, puis mesurés
une seule fois sur les CV de test. Tous les modèles sont entraînés sans les CV classés pendant l'évaluation.

Jugements : chaque offre note les catégories (2 = domaine cible, 1 = domaine voisin, 0 = sinon).

| Système | P@5 | P@10 | nDCG@10 [IC 95 %] | MAP | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 (référence) | 0,580 | 0,543 | 0,602 [0,52–0,69] | 0,419 | 0,743 |
| TF-IDF | 0,587 | 0,567 | 0,613 [0,52–0,70] | 0,455 | 0,719 |
| Compétences | 0,507 | 0,437 | 0,488 [0,39–0,59] | 0,339 | 0,611 |
| Sentence-BERT | 0,620 | 0,570 | 0,634 [0,54–0,73] | 0,473 | 0,730 |
| Catégorie | 0,807 | 0,783 | 0,839 [0,74–0,92] | 0,765 | 0,842 |
| BM25 + SBERT (50/50) | 0,600 | 0,607 | 0,655 [0,57–0,74] | 0,487 | 0,737 |
| **Mélange retenu (BM25 0,1 + TF-IDF 0,4 + compétences 0,1 + SBERT 0,4)** | **0,620** | **0,617** | **0,651 [0,57–0,74]** | **0,501** | **0,711** |
| Mélange avec catégorie (SBERT 0,4 + catégorie 0,6) | 0,813 | 0,790 | 0,841 [0,74–0,92] | 0,760 | 0,866 |

Gain du mélange retenu sur BM25 : +0,049 de nDCG@10 (IC 95 % [+0,021 ; +0,079], meilleur sur 20 offres, moins
bon sur 8).

**Pourquoi le mélange avec catégorie, mieux noté, n'est pas servi.** Les jugements étant posés par catégorie, ils
favorisent mécaniquement le signal `category` : son avance est en partie circulaire. Surtout, le test de l'API
déployée a montré que le classifieur généralise mal hors du dataset. Sur une offre courte (« Python backend
developer with FastAPI, SQL, Docker, Kubernetes and AWS ») ou sur un CV rédigé hors Kaggle, sa probabilité
maximale tombe autour de 0,1 et la classe prédite est fausse (CONSULTANT, AGRICULTURE). Avec un poids de 0,6, ce
signal remontait des CV sans rapport avec l'offre. L'ensemble a appris en partie la mise en forme des CV Kaggle,
et les étiquettes Kaggle reflètent souvent le secteur de l'employeur plutôt que le métier (une infirmière peut
être classée ADVOCATE). Le mélange retenu, fondé sur le contenu, classe correctement ces mêmes requêtes : les
premiers résultats contiennent les compétences demandées.

La règle est codée dans `production_blend` : le mélange complet n'est servi qu'avec des jugements de recruteurs
CV par CV dans `data/judgments/qrels.csv`. La commande `python -m build_index --weights ...` reconstruit l'index
avec d'autres poids sans ré-entraîner le classifieur.

## 6. Architecture logicielle

```text
app/core      configuration (pydantic-settings), Registry[T], décorateurs, descripteur Bounded, logs
app/nlp       nettoyage composable, extraction de compétences, lecteurs PDF / DOCX / TXT / HTML
app/data      ResumeDataset (Sequence immuable, validation, découpage stratifié), offres, jugements
app/ml        embeddings (cache disque), 11 ModelSpec, évaluation, ModelStore versionné, pipeline, rapport
app/ranking   scoreurs, index pré-encodé, métriques IR, évaluation, expérience de classement
app/services  ScreeningService : façade entre l'API et le ML, mode dégradé sans modèle
app/api       routes FastAPI et schémas Pydantic v2
```

Correspondance avec les concepts demandés :

| Concept | Mise en œuvre |
|---|---|
| POO | Classes abstraites `ModelSpec`, `Scorer`, `DocumentReader`, `TextCleaner`, `Normalizer` ; 11 sous-classes de modèles. `TfidfSbertSvm` hérite de `TfidfSbertLogisticRegression` et ne remplace que l'estimateur. Le pipeline d'entraînement appelle `spec.build()` sans connaître le modèle concret (polymorphisme, patron *template method*). Lecteur de document choisi selon l'extension du fichier. |
| Python avancé | `__init_subclass__` pour l'enregistrement automatique, registre générique `Registry[T]`, surcharge d'opérateurs (`0.6 * BM25Scorer() + 0.4 * TfidfScorer()`, `Lowercaser() \| ShortTokenFilter()`), descripteur `Bounded`, `Protocol`, `dataclass(frozen, slots)`, `__getstate__` pour ne jamais sérialiser les poids SBERT |
| Programmation fonctionnelle | composition du nettoyage par `functools.reduce`, `map` / `filter`, métriques IR en fonctions pures, générateurs (`weight_grid`, `chunk_words`), `lru_cache` |
| Décorateurs | `@timed` (fonctions synchrones et asynchrones, histogramme Prometheus), `@retry` avec attente exponentielle, `@require_fitted` |
| Concurrence | `ThreadPoolExecutor` pour calculer les signaux en parallèle et lire les PDF, `asyncio.gather` + `asyncio.to_thread` pour les fichiers envoyés à l'API, `run_in_threadpool` pour le calcul lourd, validation croisée multi-processus |
| NLP | nettoyage (Unicode, données personnelles, termes techniques comme C++ ou .NET), TF-IDF mots et caractères, BM25, Sentence-BERT, extraction de compétences |
| FastAPI | 7 routes, validation Pydantic (tailles, bornes, identifiants uniques), injection de dépendances, gestion d'erreurs sans fuite d'exceptions, `lifespan`, interface web servie par l'API |
| MLOps | artefacts versionnés et horodatés avec empreinte SHA-256 vérifiée au chargement, métadonnées (commit git, versions des bibliothèques, empreinte du dataset, métriques), rapport généré automatiquement, versions figées dans `constraints.txt`, cache d'embeddings, CI, Docker avec healthcheck, métriques Prometheus |

## 7. Exécution

```bash
pip install -r requirements-dev.txt
python -m train                  # entraînement, évaluation, sauvegarde, rapport
python -m pytest                 # 57 tests
python -m uvicorn app.main:app   # API + interface sur http://localhost:8000
docker compose up --build -d     # version conteneurisée
```

## 8. Limites et pistes

- Les étiquettes Kaggle se recouvrent ; une partie des erreurs est une ambiguïté des catégories elles-mêmes.
- Le classifieur atteint 81,5 % sur les CV Kaggle mais généralise mal aux textes courts et aux CV d'autres
  sources : il sert à afficher une catégorie indicative, pas à classer.
- Les jugements de classement sont au niveau de la catégorie ; des jugements de recruteurs sont la prochaine
  étape pour mesurer la pertinence fine.
- Les classes AUTOMOBILE et BPO ont trop peu d'exemples (36 et 22 CV) pour être bien apprises.
- Le dataset est anglophone ; un modèle multilingue serait nécessaire pour des CV en français.
- Pistes : ajuster les hyper-paramètres de LightGBM par validation croisée imbriquée, ajouter un signal
  Sentence-BERT à l'ensemble, collecter des jugements de recruteurs.
- Le score sert à prioriser une revue humaine ; il ne doit pas décider seul d'une embauche.
