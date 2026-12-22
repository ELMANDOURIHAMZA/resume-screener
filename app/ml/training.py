"""The full training pipeline behind ``python -m train``.

1. Load and validate ``Resume.csv``.
2. Stratified 80/20 split; the test part is locked away until step 4.
3. Stratified 5-fold cross-validation of every candidate on the training part;
   the best mean macro-F1 wins.
4. Fit winner, logistic-regression baseline (and legacy model) on the training
   part, measure them once on the test part, McNemar test winner vs baseline.
5. Robustness: classify the original PDFs of the test resumes.
6. Ranking experiment on the 30 reference job offers (weights tuned on a
   validation split, reported on the test part, compared to BM25).
7. Refit the winner on all data, build the production ranking index, save both
   as new versions, and write ``docs/results.md`` plus the JSON summaries.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.data.dataset import ResumeDataset
from app.data.job_offers import RelevanceJudgments, load_job_offers
from app.ml.artifacts import INDEX_NAME, ModelArtifact, ModelStore
from app.ml.classifiers import ModelSpec
from app.ml.embeddings import SentenceEmbedder, shared_embedder
from app.ml.evaluation import ClassificationEvaluator, CVResult, HoldoutResult, mcnemar_p_value
from app.ml.reporting import MarkdownDocument, pct, plot_confusion_matrix
from app.nlp.readers import DocumentReader, DocumentReadError
from app.ranking.experiment import RankingExperiment, RankingExperimentResult, build_scorer
from app.ranking.index import CandidateDocument, RankingIndex

logger = logging.getLogger(__name__)

BASELINE = "logreg_baseline"
LEGACY = "legacy_ensemble"
FAST_SPECS = ("logreg_baseline", "logreg_balanced", "linear_svm")


def production_blend(ranking: RankingExperimentResult) -> tuple[str, dict[str, float]]:
    """Blend served in production.

    With category-level judgments only, the category signal is judged against labels derived from the
    same categories, so its measured gain is partly circular; the blend without it is served instead.
    Resume-level judgments (data/judgments/qrels.csv) remove that bias and allow the full blend.
    """
    if ranking.resume_level_judgments:
        return "hybrid tuned", ranking.tuned_weights
    return "hybrid tuned, no category", ranking.tuned_weights_no_category


@dataclass
class PdfRobustness:
    n_pdfs: int
    n_missing: int
    n_unreadable: int
    accuracy_csv_text: float
    accuracy_pdf_text: float
    agreement: float


@dataclass
class TrainingSummary:
    dataset: ResumeDataset
    cv_results: list[CVResult]
    best: str
    holdout: dict[str, HoldoutResult]
    mcnemar: dict[str, tuple[int, int, float]]
    pdf: PdfRobustness | None
    ranking: RankingExperimentResult | None
    classifier_artifact: ModelArtifact | None
    index_artifact: ModelArtifact | None
    seconds: float
    report_path: Path | None = None
    notes: list[str] = field(default_factory=list)


class TrainingPipeline:
    def __init__(
        self,
        settings: Settings,
        specs: list[str] | None = None,
        run_ranking: bool = True,
        save: bool = True,
        write_report: bool = True,
    ) -> None:
        self.settings = settings
        self.run_ranking = run_ranking
        self.save = save
        self.write_report = write_report
        self.embedder: SentenceEmbedder | None = (
            shared_embedder(settings.embedding_model, str(settings.cache_dir))
            if settings.use_embeddings
            else None
        )
        embeddings_ok = bool(self.embedder and self.embedder.available)
        if self.embedder is not None and not embeddings_ok:
            logger.warning("embeddings requested but unavailable: SBERT candidates are skipped")
            self.embedder = None
        self.spec_names = specs or ModelSpec.names(include_embeddings=embeddings_ok)
        if BASELINE not in self.spec_names:
            self.spec_names.insert(0, BASELINE)
        # Cheap models first, so their results are logged before the slow ones start.
        self.spec_names.sort(key=lambda name: ModelSpec.registry.get(name).expensive)
        self.evaluator = ClassificationEvaluator(settings.cv_folds, settings.random_state, settings.n_jobs)
        self.store = ModelStore(settings.models_dir)

    def _spec(self, name: str) -> ModelSpec:
        return ModelSpec.create(
            name,
            random_state=self.settings.random_state,
            embedding_model=self.settings.embedding_model,
            cache_dir=self.settings.cache_dir,
        )

    # ------------------------------------------------------------------------------------------
    def run(self) -> TrainingSummary:
        start = time.perf_counter()
        dataset = ResumeDataset.from_csv(self.settings.dataset_path)
        train, test = dataset.split(self.settings.test_size, self.settings.random_state)
        logger.info(
            "split: %d train / %d test resumes, %d classes", len(train), len(test), len(dataset.classes)
        )

        if self.embedder is not None:
            logger.info("pre-computing embeddings for the whole corpus (cached on disk)")
            self.embedder.encode(dataset.texts)

        cv_results = [self.evaluator.cross_validate(self._spec(name), train) for name in self.spec_names]
        ranked = sorted(cv_results, key=lambda r: r.mean("f1_macro"), reverse=True)
        best = ranked[0].name
        logger.info("selected %s (CV macro-F1 %.4f)", best, ranked[0].mean("f1_macro"))

        holdout_names = list(
            dict.fromkeys([best, BASELINE, *([LEGACY] if LEGACY in self.spec_names else [])])
        )
        holdout: dict[str, HoldoutResult] = {}
        fitted = {}
        for name in holdout_names:
            fitted[name], holdout[name] = self.evaluator.holdout(self._spec(name), train, test)
            logger.info("holdout %-20s %s", name, holdout[name].summary())
        mcnemar = {
            name: mcnemar_p_value(test.labels, holdout[best].y_pred, holdout[name].y_pred)
            for name in holdout_names
            if name != best
        }

        pdf = self._pdf_robustness(fitted[best], test)
        ranking = None
        if self.run_ranking:
            offers = load_job_offers(self.settings.job_offers_path)
            judgments = RelevanceJudgments.from_csv(self.settings.qrels_path)
            ranking = RankingExperiment(
                offers, self._spec(best), self.embedder, judgments, self.settings.random_state
            ).run(train, test)

        classifier_artifact = index_artifact = None
        summary = TrainingSummary(dataset, cv_results, best, holdout, mcnemar, pdf, ranking, None, None, 0.0)
        if self.save:
            classifier_artifact, index_artifact = self._save_production(summary)
            summary.classifier_artifact, summary.index_artifact = classifier_artifact, index_artifact
        summary.seconds = time.perf_counter() - start
        if self.write_report:
            summary.report_path = ReportWriter(self.settings).write(summary)
        logger.info("training pipeline finished in %.0fs", summary.seconds)
        return summary

    # ------------------------------------------------------------------------------------------
    def _pdf_robustness(self, model, test: ResumeDataset) -> PdfRobustness | None:
        pdf_dir = self.settings.pdf_dir
        if not pdf_dir.is_dir():
            logger.info("no PDF folder at %s: robustness check skipped", pdf_dir)
            return None
        paths = [pdf_dir / record.category / f"{record.id}.pdf" for record in test]
        reader = DocumentReader.for_filename("x.pdf")

        def read(path: Path) -> str | None:
            if not path.is_file():
                return None
            try:
                return reader.read_path(path)
            except DocumentReadError:
                return ""

        with ThreadPoolExecutor(max_workers=8) as pool:
            texts = list(pool.map(read, paths))
        missing = sum(text is None for text in texts)
        unreadable = sum(text == "" for text in texts)
        keep = [i for i, text in enumerate(texts) if text]
        if not keep:
            return None
        labels = test.labels[keep]
        from_csv = model.predict([test.texts[i] for i in keep])
        from_pdf = model.predict([texts[i] for i in keep])
        result = PdfRobustness(
            n_pdfs=len(keep),
            n_missing=missing,
            n_unreadable=unreadable,
            accuracy_csv_text=float(np.mean(from_csv == labels)),
            accuracy_pdf_text=float(np.mean(from_pdf == labels)),
            agreement=float(np.mean(from_csv == from_pdf)),
        )
        logger.info("PDF robustness: %s", result)
        return result

    def _save_production(self, summary: TrainingSummary) -> tuple[ModelArtifact, ModelArtifact | None]:
        dataset, best = summary.dataset, summary.best
        logger.info("refitting %s on all %d resumes for production", best, len(dataset))
        final = self._spec(best).build().fit(dataset.texts, dataset.labels)
        best_cv = next(r for r in summary.cv_results if r.name == best)
        classifier_meta = {
            "model": best,
            "summary": best_cv.summary,
            "classes": dataset.classes,
            "trained_on": "all resumes (train + test) after evaluation",
            "dataset": {
                "path": dataset.source.name if dataset.source else None,
                "sha256": dataset.sha256,
                **(dataset.report.as_dict() if dataset.report else {}),
            },
            "protocol": {
                "test_size": self.settings.test_size,
                "cv_folds": self.settings.cv_folds,
                "random_state": self.settings.random_state,
                "selection_metric": "cv f1_macro (mean)",
            },
            "cv": best_cv.as_dict(),
            "holdout": summary.holdout[best].summary(),
            "baseline_holdout": summary.holdout[BASELINE].summary(),
        }
        classifier = self.store.save(self.settings.classifier_name, final, classifier_meta)
        self._write_json(self.settings.classifier_meta_path, classifier.metadata)

        if summary.ranking is None:
            return classifier, None
        system_name, weights = production_blend(summary.ranking)
        scorer = build_scorer(final, self.embedder).with_weights(weights).fit(dataset.texts)
        index = RankingIndex(scorer).build([CandidateDocument(r.id, r.text, r.category) for r in dataset])
        hybrid = summary.ranking.system(system_name)
        index_meta = {
            "system": system_name,
            "weights": scorer.weights,
            "components": [name for name in scorer.weights],
            "classifier_version": classifier.version,
            "corpus_size": index.size,
            "embedding_model": self.settings.embedding_model if "sbert" in scorer.weights else None,
            "test_metrics": {m: round(hybrid.mean(m), 4) for m in hybrid.per_offer},
        }
        index_artifact = self.store.save(INDEX_NAME, index, index_meta)
        self._write_json(self.settings.ranking_config_path, index_artifact.metadata)
        return classifier, index_artifact

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


class ReportWriter:
    """Renders ``docs/results.md`` from a :class:`TrainingSummary`. Every number is measured, none typed."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def write(self, s: TrainingSummary) -> Path:
        docs = self.settings.docs_dir
        best = s.holdout[s.best]
        figure = plot_confusion_matrix(
            best.confusion,
            best.labels,
            docs / "figures" / "confusion_matrix.png",
            f"{s.best}: matrice de confusion sur le test (n={len(best.y_true)})",
        )
        report = s.dataset.report
        doc = MarkdownDocument()
        doc.heading("Résultats mesurés", 1).paragraph(
            "Fichier généré par `python -m train` : ne pas éditer à la main.",
            f"Durée du pipeline : {s.seconds / 60:.1f} min."
            + (
                f" Version du classifieur : `{s.classifier_artifact.version}`."
                if s.classifier_artifact
                else ""
            ),
        )

        doc.heading("1. Données")
        if report:
            doc.paragraph(
                f"`Resume.csv` : {report.rows_read} lignes lues, **{report.kept} CV gardés** "
                f"({report.dropped_short} trop court(s) < 100 caractères, {report.dropped_duplicates} doublon(s) "
                f"de texte, {report.recovered_from_html} texte(s) récupéré(s) depuis `Resume_html`). "
                f"{len(s.dataset.classes)} catégories. SHA-256 : `{(s.dataset.sha256 or '')[:16]}…`."
            )
        distribution = s.dataset.class_distribution()
        doc.paragraph(
            f"Déséquilibre : de {max(distribution.values())} CV ({next(iter(distribution))}) "
            f"à {min(distribution.values())} CV ({list(distribution)[-1]})."
        )

        doc.heading("2. Protocole")
        doc.bullets(
            [
                f"Découpage stratifié {int((1 - self.settings.test_size) * 100)}/"
                f"{int(self.settings.test_size * 100)} (graine {self.settings.random_state}) ; "
                f"le test ({len(best.y_true)} CV) n'est utilisé qu'une fois, à la fin.",
                f"Sélection par validation croisée stratifiée à {self.settings.cv_folds} plis sur le train ; "
                "critère : F1 macro moyen (chaque catégorie pèse autant, même BPO).",
                "Nettoyage, TF-IDF et SMOTE sont des étapes du pipeline : ils sont ré-appris dans chaque pli, "
                "sans jamais voir les données d'évaluation.",
                "Le modèle servi en production est ensuite ré-entraîné sur tous les CV.",
            ]
        )

        doc.heading("3. Validation croisée (train)")
        rows = sorted(s.cv_results, key=lambda r: r.mean("f1_macro"), reverse=True)
        doc.table(
            ["Modèle", "Description", "F1 macro", "Accuracy", "Balanced acc.", "Temps"],
            [
                [
                    f"**{r.name}**" if r.name == s.best else r.name,
                    r.summary,
                    f"{r.mean('f1_macro'):.4f} ± {r.std('f1_macro'):.4f}",
                    f"{r.mean('accuracy'):.4f} ± {r.std('accuracy'):.4f}",
                    f"{r.mean('balanced_accuracy'):.4f}",
                    f"{r.seconds:.0f} s",
                ]
                for r in rows
            ],
            align="llrrrr",
        )

        doc.heading("4. Test holdout")
        doc.table(
            ["Modèle", "Accuracy", "F1 macro", "F1 pondéré", "Balanced acc."],
            [
                [
                    name,
                    pct(h.accuracy),
                    f"{h.f1_macro:.4f}",
                    f"{h.f1_weighted:.4f}",
                    f"{h.balanced_accuracy:.4f}",
                ]
                for name, h in s.holdout.items()
            ],
        )
        for name, (only_best, only_other, p_value) in s.mcnemar.items():
            doc.paragraph(
                f"McNemar {s.best} vs {name} : {only_best} CV corrects seulement pour {s.best}, "
                f"{only_other} seulement pour {name}, p = {p_value:.4f}"
                + (" (différence significative à 5 %)." if p_value < 0.05 else " (non significatif à 5 %).")
            )

        doc.heading(f"5. Rapport par classe ({s.best}, test)")
        doc.table(
            ["Catégorie", "Précision", "Rappel", "F1", "Support"],
            [[c["label"], c["precision"], c["recall"], c["f1"], c["support"]] for c in best.per_class()],
        )
        doc.image("Matrice de confusion", f"figures/{figure.name}")
        doc.paragraph("Confusions les plus fréquentes (réel → prédit) :")
        doc.bullets(f"{a} → {b} : {n}" for a, b, n in best.top_confusions())

        if s.pdf:
            doc.heading("6. Robustesse sur les PDF originaux")
            doc.paragraph(
                f"Les {s.pdf.n_pdfs} CV du test ont été relus depuis leurs PDF (PyMuPDF) puis classés par le "
                f"modèle entraîné sur le train. Accuracy texte CSV : {pct(s.pdf.accuracy_csv_text)} ; "
                f"texte extrait du PDF : {pct(s.pdf.accuracy_pdf_text)} ; prédictions identiques : "
                f"{pct(s.pdf.agreement)}. PDF absents : {s.pdf.n_missing}, illisibles : {s.pdf.n_unreadable}."
            )

        if s.ranking:
            self._ranking_section(doc, s.ranking)

        doc.heading("Limites")
        doc.bullets(
            [
                "Les catégories Kaggle se recouvrent (ex. FINANCE / ACCOUNTANT / BANKING, SALES / "
                "BUSINESS-DEVELOPMENT) : une partie des « erreurs » est une ambiguïté du libellé.",
                "Les jugements de classement sont posés au niveau de la catégorie, pas CV par CV : ils "
                "favorisent mécaniquement le score « category ». Des jugements recruteur dans "
                "`data/judgments/qrels.csv` remplacent automatiquement le proxy.",
                "Dataset anglophone et nord-américain ; le score aide une revue humaine, il ne décide pas.",
            ]
        )
        return doc.write(docs / "results.md")

    @staticmethod
    def _ranking_section(doc: MarkdownDocument, r: RankingExperimentResult) -> None:
        doc.heading("7. Classement des CV")
        doc.paragraph(
            f"{r.n_offers} offres de référence (`data/job_offers.json`). Pertinence graduée : 2 = catégorie "
            "cible de l'offre, 1 = catégorie voisine, 0 = sinon"
            + (", complétée par des jugements CV par CV." if r.resume_level_judgments else ".")
            + f" Les poids du mélange sont choisis sur {r.validation_size} CV de validation "
            f"({r.grid_size} combinaisons, critère nDCG@10), puis le classement est mesuré une fois sur les "
            f"{r.corpus_size} CV du test, jamais vus par les modèles. P@k, MAP et MRR comptent comme pertinent "
            "un CV de grade 2."
        )
        headers = ["Système", "P@5", "P@10", "nDCG@5", "nDCG@10 [IC 95 %]", "MAP", "MRR"]
        rows = []
        for system in r.systems:
            low, high = system.bootstrap_ci("ndcg@10")
            rows.append(
                [
                    system.name,
                    system.mean("p@5"),
                    system.mean("p@10"),
                    system.mean("ndcg@5"),
                    f"{system.mean('ndcg@10'):.4f} [{low:.3f}–{high:.3f}]",
                    system.mean("map"),
                    system.mean("mrr"),
                ]
            )
        doc.table(headers, rows)
        doc.paragraph("Comparaison appariée à BM25 (référence), nDCG@10, bootstrap sur les offres :")
        doc.table(
            ["Système", "Écart moyen", "IC 95 %", "Gagne / perd (offres)"],
            [
                [
                    name,
                    f"{c['mean_diff']:+.4f}",
                    f"[{c['ci_low']:+.3f} ; {c['ci_high']:+.3f}]",
                    f"{c['wins']} / {c['losses']}",
                ]
                for name, c in r.comparisons.items()
            ],
        )
        system_name, weights = production_blend(r)
        doc.paragraph(
            "Meilleur mélange avec le score de catégorie : "
            + ", ".join(f"{k} = {v:.1f}" for k, v in r.tuned_weights.items() if v > 0)
            + ". Sans lui : "
            + ", ".join(f"{k} = {v:.1f}" for k, v in r.tuned_weights_no_category.items() if v > 0)
            + f". **Retenu pour la production : « {system_name} »** ("
            + ", ".join(f"{k} = {v:.1f}" for k, v in weights.items() if v > 0)
            + ")."
            + (
                ""
                if r.resume_level_judgments
                else " Le score de catégorie est écarté tant qu'il n'existe pas de jugements CV par CV : "
                "les jugements par catégorie le favorisent mécaniquement, et le classifieur, appris sur la "
                "mise en forme des CV Kaggle, est peu fiable sur des offres courtes ou des CV d'autres sources."
            )
        )
