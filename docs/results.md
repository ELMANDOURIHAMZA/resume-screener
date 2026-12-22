# Résultats mesurés

Fichier généré par `python -m train` : ne pas éditer à la main.
Durée du pipeline : 422.6 min. Version du classifieur : `20261222T112743618099Z`.

## 1. Données

`Resume.csv` : 2484 lignes lues, **2481 CV gardés** (1 trop court(s) < 100 caractères, 2 doublon(s) de texte, 0 texte(s) récupéré(s) depuis `Resume_html`). 24 catégories. SHA-256 : `816a7cd985a9a41e…`.

Déséquilibre : de 120 CV (INFORMATION-TECHNOLOGY) à 22 CV (BPO).

## 2. Protocole

- Découpage stratifié 80/20 (graine 42) ; le test (497 CV) n'est utilisé qu'une fois, à la fin.
- Sélection par validation croisée stratifiée à 5 plis sur le train ; critère : F1 macro moyen (chaque catégorie pèse autant, même BPO).
- Nettoyage, TF-IDF et SMOTE sont des étapes du pipeline : ils sont ré-appris dans chaque pli, sans jamais voir les données d'évaluation.
- Le modèle servi en production est ensuite ré-entraîné sur tous les CV.

## 3. Validation croisée (train)

| Modèle | Description | F1 macro | Accuracy | Balanced acc. | Temps |
| --- | --- | ---: | ---: | ---: | ---: |
| **legacy_ensemble** | Original model: TF-IDF 1-3 grams + SMOTE + soft vote (LR, LightGBM, RF) | 0.7285 ± 0.0212 | 0.7767 ± 0.0178 | 0.7315 | 501 s |
| tfidf_sbert_svm | TF-IDF + Sentence-BERT features concatenated + calibrated linear SVM | 0.6441 ± 0.0258 | 0.6845 ± 0.0206 | 0.6455 | 106 s |
| tfidf_sbert_logreg | TF-IDF + Sentence-BERT features concatenated + logistic regression | 0.6311 ± 0.0262 | 0.6754 ± 0.0243 | 0.6348 | 272 s |
| word_char_svm | Word (1-2) + character (3-5) TF-IDF + calibrated linear SVM | 0.6300 ± 0.0198 | 0.6688 ± 0.0221 | 0.6323 | 139 s |
| linear_svm | TF-IDF + calibrated linear SVM, class_weight='balanced' | 0.6246 ± 0.0236 | 0.6643 ± 0.0218 | 0.6277 | 32 s |
| sbert_logreg | Sentence-BERT (MiniLM, chunked mean pooling) + logistic regression | 0.6134 ± 0.0252 | 0.6507 ± 0.0265 | 0.6176 | 24 s |
| soft_voting | Soft vote of logistic regression, calibrated SVM and Complement NB | 0.6096 ± 0.0316 | 0.6572 ± 0.0248 | 0.6179 | 105 s |
| logreg_balanced | TF-IDF + logistic regression, C=10, class_weight='balanced', no SMOTE | 0.5881 ± 0.0299 | 0.6446 ± 0.0238 | 0.6000 | 4033 s |
| smote_logreg | TF-IDF + SMOTE (inside the training folds) + logistic regression, C=10 | 0.5870 ± 0.0274 | 0.6456 ± 0.0224 | 0.6001 | 103 s |
| logreg_baseline | TF-IDF (1-2 grams) + logistic regression, default settings (reference) | 0.5262 ± 0.0220 | 0.6078 ± 0.0147 | 0.5560 | 89 s |
| complement_nb | TF-IDF + Complement Naive Bayes (designed for imbalanced text) | 0.5155 ± 0.0344 | 0.5872 ± 0.0241 | 0.5452 | 34 s |

## 4. Test holdout

| Modèle | Accuracy | F1 macro | F1 pondéré | Balanced acc. |
| --- | ---: | ---: | ---: | ---: |
| legacy_ensemble | 81.5 % | 0.7900 | 0.8090 | 0.7826 |
| logreg_baseline | 61.4 % | 0.5314 | 0.5798 | 0.5601 |

McNemar legacy_ensemble vs logreg_baseline : 102 CV corrects seulement pour legacy_ensemble, 2 seulement pour logreg_baseline, p = 0.0000 (différence significative à 5 %).

## 5. Rapport par classe (legacy_ensemble, test)

| Catégorie | Précision | Rappel | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ACCOUNTANT | 0.7190 | 0.9580 | 0.8210 | 24 |
| ADVOCATE | 0.7310 | 0.7920 | 0.7600 | 24 |
| AGRICULTURE | 1.0000 | 0.6150 | 0.7620 | 13 |
| APPAREL | 0.9000 | 0.4740 | 0.6210 | 19 |
| ARTS | 0.7500 | 0.5710 | 0.6490 | 21 |
| AUTOMOBILE | 0.6670 | 0.2860 | 0.4000 | 7 |
| AVIATION | 0.9550 | 0.9130 | 0.9330 | 23 |
| BANKING | 0.8100 | 0.7390 | 0.7730 | 23 |
| BPO | 1.0000 | 0.5000 | 0.6670 | 4 |
| BUSINESS-DEVELOPMENT | 0.9580 | 0.9580 | 0.9580 | 24 |
| CHEF | 0.9000 | 0.7500 | 0.8180 | 24 |
| CONSTRUCTION | 0.9000 | 0.8180 | 0.8570 | 22 |
| CONSULTANT | 0.7830 | 0.7830 | 0.7830 | 23 |
| DESIGNER | 0.8400 | 1.0000 | 0.9130 | 21 |
| DIGITAL-MEDIA | 0.9330 | 0.7370 | 0.8240 | 19 |
| ENGINEERING | 0.8400 | 0.8750 | 0.8570 | 24 |
| FINANCE | 0.8570 | 0.7500 | 0.8000 | 24 |
| FITNESS | 0.8000 | 0.8330 | 0.8160 | 24 |
| HEALTHCARE | 0.7390 | 0.7390 | 0.7390 | 23 |
| HR | 0.8150 | 1.0000 | 0.8980 | 22 |
| INFORMATION-TECHNOLOGY | 0.8000 | 1.0000 | 0.8890 | 24 |
| PUBLIC-RELATIONS | 0.7600 | 0.8640 | 0.8090 | 22 |
| SALES | 0.6790 | 0.8260 | 0.7450 | 23 |
| TEACHER | 0.7690 | 1.0000 | 0.8700 | 20 |

![Matrice de confusion](figures/confusion_matrix.png)

Confusions les plus fréquentes (réel → prédit) :

- FINANCE → ACCOUNTANT : 6
- APPAREL → SALES : 3
- ARTS → TEACHER : 3
- ADVOCATE → HEALTHCARE : 2
- ADVOCATE → HR : 2
- APPAREL → DESIGNER : 2
- ARTS → SALES : 2
- AUTOMOBILE → ADVOCATE : 2

## 6. Robustesse sur les PDF originaux

Les 497 CV du test ont été relus depuis leurs PDF (PyMuPDF) puis classés par le modèle entraîné sur le train. Accuracy texte CSV : 81.5 % ; texte extrait du PDF : 81.5 % ; prédictions identiques : 100.0 %. PDF absents : 0, illisibles : 0.

## 7. Classement des CV

30 offres de référence (`data/job_offers.json`). Pertinence graduée : 2 = catégorie cible de l'offre, 1 = catégorie voisine, 0 = sinon. Les poids du mélange sont choisis sur 496 CV de validation (1001 combinaisons, critère nDCG@10), puis le classement est mesuré une fois sur les 497 CV du test, jamais vus par les modèles. P@k, MAP et MRR comptent comme pertinent un CV de grade 2.

| Système | P@5 | P@10 | nDCG@5 | nDCG@10 [IC 95 %] | MAP | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.5800 | 0.5433 | 0.6229 | 0.6016 [0.517–0.688] | 0.4190 | 0.7431 |
| tfidf | 0.5867 | 0.5667 | 0.6223 | 0.6128 [0.524–0.704] | 0.4550 | 0.7193 |
| skills | 0.5067 | 0.4367 | 0.5285 | 0.4879 [0.392–0.586] | 0.3385 | 0.6111 |
| sbert | 0.6200 | 0.5700 | 0.6630 | 0.6341 [0.536–0.732] | 0.4734 | 0.7295 |
| category | 0.8067 | 0.7833 | 0.8497 | 0.8392 [0.739–0.922] | 0.7646 | 0.8419 |
| bm25+sbert (50/50) | 0.6000 | 0.6067 | 0.6518 | 0.6554 [0.568–0.738] | 0.4870 | 0.7373 |
| hybrid tuned, no category | 0.6200 | 0.6167 | 0.6436 | 0.6506 [0.566–0.736] | 0.5005 | 0.7114 |
| hybrid tuned | 0.8133 | 0.7900 | 0.8532 | 0.8413 [0.742–0.923] | 0.7600 | 0.8657 |

Comparaison appariée à BM25 (référence), nDCG@10, bootstrap sur les offres :

| Système | Écart moyen | IC 95 % | Gagne / perd (offres) |
| --- | ---: | ---: | ---: |
| tfidf | +0.0112 | [-0.024 ; +0.044] | 16 / 11 |
| skills | -0.1137 | [-0.182 ; -0.046] | 7 / 21 |
| sbert | +0.0325 | [-0.014 ; +0.083] | 14 / 13 |
| category | +0.2376 | [+0.149 ; +0.327] | 24 / 3 |
| bm25+sbert (50/50) | +0.0538 | [+0.026 ; +0.085] | 22 / 5 |
| hybrid tuned, no category | +0.0490 | [+0.021 ; +0.079] | 20 / 8 |
| hybrid tuned | +0.2397 | [+0.150 ; +0.330] | 23 / 4 |

Meilleur mélange avec le score de catégorie : sbert = 0.4, category = 0.6. Sans lui : bm25 = 0.1, tfidf = 0.4, skills = 0.1, sbert = 0.4. **Retenu pour la production : « hybrid tuned, no category »** (bm25 = 0.1, tfidf = 0.4, skills = 0.1, sbert = 0.4). Le score de catégorie est écarté tant qu'il n'existe pas de jugements CV par CV : les jugements par catégorie le favorisent mécaniquement, et le classifieur, appris sur la mise en forme des CV Kaggle, est peu fiable sur des offres courtes ou des CV d'autres sources.

## Limites

- Les catégories Kaggle se recouvrent (ex. FINANCE / ACCOUNTANT / BANKING, SALES / BUSINESS-DEVELOPMENT) : une partie des « erreurs » est une ambiguïté du libellé.
- Les jugements de classement sont posés au niveau de la catégorie, pas CV par CV : ils favorisent mécaniquement le score « category ». Des jugements recruteur dans `data/judgments/qrels.csv` remplacent automatiquement le proxy.
- Dataset anglophone et nord-américain ; le score aide une revue humaine, il ne décide pas.
