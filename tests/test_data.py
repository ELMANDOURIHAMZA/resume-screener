import json
from collections import Counter

import pandas as pd
import pytest

from app.data.dataset import DatasetError, ResumeDataset, ResumeRecord
from app.data.job_offers import JobOffer, RelevanceJudgments, load_job_offers
from tests.conftest import synthetic_frame

LONG = "x" * 150


def test_from_frame_cleans_dedups_and_recovers_html():
    frame = pd.DataFrame(
        [
            {"ID": 1, "Resume_str": LONG, "Resume_html": "", "Category": " hr "},
            {"ID": 2, "Resume_str": LONG, "Resume_html": "", "Category": "HR"},  # duplicate text
            {"ID": 3, "Resume_str": "short", "Resume_html": "", "Category": "HR"},  # too short
            {"ID": 4, "Resume_str": "", "Resume_html": f"<p>{'y' * 150}</p>", "Category": "Chef"},
            {"ID": 5, "Resume_str": LONG + "z", "Resume_html": "", "Category": None},  # no label
        ]
    )
    dataset = ResumeDataset.from_frame(frame)
    assert [r.id for r in dataset] == ["1", "4"]
    assert dataset[0].category == "HR"
    assert dataset.report.as_dict() == {
        "rows_read": 4,
        "kept": 2,
        "recovered_from_html": 1,
        "dropped_short": 1,
        "dropped_duplicates": 1,
    }
    assert isinstance(dataset[0:1], ResumeDataset)


def test_split_is_stratified_and_disjoint(workspace):
    dataset = ResumeDataset.from_csv(workspace / "Resume.csv")
    assert len(dataset) == 100 and dataset.sha256
    train, test = dataset.split(0.2, 42)
    assert len(train) == 80 and len(test) == 20
    assert not set(train.ids) & set(test.ids)
    assert set(Counter(test.labels.tolist()).values()) == {5}
    assert dataset.classes == sorted(dataset.class_distribution())


def test_from_csv_errors(tmp_path):
    with pytest.raises(DatasetError, match=r"DATA\.md"):
        ResumeDataset.from_csv(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    synthetic_frame(2).drop(columns=["Category"]).to_csv(bad, index=False)
    with pytest.raises(DatasetError, match="Category"):
        ResumeDataset.from_csv(bad)


def test_job_offers_and_judgments(tmp_path):
    path = tmp_path / "offers.json"
    path.write_text(
        json.dumps(
            [
                {"id": "A", "title": "Chef", "description": "Cook", "relevance": {"chef": 2, "fitness": 1}},
            ]
        ),
        encoding="utf-8",
    )
    offer = load_job_offers(path)[0]
    assert offer.target_category == "CHEF" and offer.text.startswith("Chef.")

    chef = ResumeRecord("r1", "text", "CHEF")
    other = ResumeRecord("r2", "text", "HR")
    qrels = tmp_path / "qrels.csv"
    qrels.write_text("offer_id,resume_id,relevance\nA,r1,0\n", encoding="utf-8")
    judgments = RelevanceJudgments.from_csv(qrels)
    assert judgments.has_resume_level
    assert judgments.grades(offer, [chef, other]) == {"r1": 0, "r2": 0}
    assert RelevanceJudgments.from_csv(None).grade(offer, chef) == 2

    path.write_text(json.dumps([{"id": "A", "title": "t", "description": "d"}] * 2), encoding="utf-8")
    with pytest.raises(ValueError):
        load_job_offers(path)


def test_real_job_offers_file_is_valid():
    from app.core.config import DATA_DIR

    offers = load_job_offers(DATA_DIR / "job_offers.json")
    assert len(offers) == 30
    assert all(isinstance(o, JobOffer) and 2 in o.relevance.values() for o in offers)
    assert len({o.target_category for o in offers}) == 24
