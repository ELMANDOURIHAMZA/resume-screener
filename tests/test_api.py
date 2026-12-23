import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.screening import ScreeningService

JOB = "Backend developer with python, sql, docker, kubernetes and aws experience on linux servers."
PY_CV = "Python developer. Built django microservices with docker and kubernetes on aws, sql and git daily."
CHEF_CV = "Executive chef. Menu development, kitchen management, food safety, catering and banquet service."


@pytest.fixture(scope="module")
def client(trained, settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def degraded_client(settings, tmp_path_factory):
    empty = settings.model_copy(update={"models_dir": tmp_path_factory.mktemp("no-models")})
    with TestClient(create_app(empty, ScreeningService.load(empty))) as test_client:
        yield test_client


def pdf_bytes(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    return document.tobytes()


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "X-Request-ID" in response.headers and "X-Process-Time-Ms" in response.headers


def test_ready_and_model_info(client):
    ready = client.get("/api/v1/ready").json()
    assert ready == {
        "ready": True,
        "classifier": True,
        "ranking_index": True,
        "corpus_size": 100,
        "warnings": [],
    }
    info = client.get("/api/v1/model").json()
    assert info["classifier"]["holdout"]["accuracy"] > 0.9
    assert len(info["classes"]) == 4
    assert info["ranking_index"]["corpus_size"] == 100


def test_classify(client):
    body = client.post("/api/v1/classify", json={"text": CHEF_CV}).json()
    assert body["label"] == "CHEF"
    assert 0 < body["confidence"] <= 1 and len(body["top"]) == 3


def test_rank_corpus(client):
    body = client.post("/api/v1/rank", json={"job_description": JOB, "top_k": 5}).json()
    assert body["source"] == "corpus" and body["n_candidates"] == 100
    assert len(body["results"]) == 5
    assert all(r["category"] == "INFORMATION-TECHNOLOGY" for r in body["results"])
    assert body["offer_category"]["label"] == "INFORMATION-TECHNOLOGY"
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_rank_supplied_resumes(client):
    payload = {
        "job_description": JOB,
        "resumes": [{"id": "chef", "text": CHEF_CV}, {"id": "dev", "text": PY_CV}],
    }
    body = client.post("/api/v1/rank", json=payload).json()
    assert body["source"] == "request"
    assert [r["resume_id"] for r in body["results"]] == ["dev", "chef"]
    top = body["results"][0]
    assert {"python", "docker"} <= set(top["matched_skills"])
    assert top["predicted_category"] == "INFORMATION-TECHNOLOGY"
    assert set(top["components"]) == set(body["weights"])


@pytest.mark.parametrize(
    "payload",
    [
        {"job_description": "too short"},
        {"job_description": JOB, "top_k": 0},
        {"job_description": JOB, "top_k": 101},
        {"job_description": JOB, "resumes": [{"id": "a", "text": PY_CV}, {"id": "a", "text": CHEF_CV}]},
        {"job_description": JOB, "resumes": [{"id": "", "text": PY_CV}]},
        {"job_description": JOB, "resumes": [{"id": "a", "text": "tiny"}]},
        {"resumes": []},
    ],
)
def test_rank_schema_validation(client, payload):
    assert client.post("/api/v1/rank", json=payload).status_code == 422


def test_classify_schema_validation(client):
    assert client.post("/api/v1/classify", json={"text": "short"}).status_code == 422
    assert client.post("/api/v1/classify", json={}).status_code == 422


def test_rank_files(client):
    files = [
        ("files", ("dev.pdf", pdf_bytes(PY_CV), "application/pdf")),
        ("files", ("chef.txt", CHEF_CV.encode(), "text/plain")),
        ("files", ("virus.exe", b"MZ", "application/octet-stream")),
        ("files", ("broken.pdf", b"not a pdf", "application/pdf")),
    ]
    response = client.post("/api/v1/rank/files", data={"job_description": JOB, "top_k": "5"}, files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [r["resume_id"] for r in body["results"]] == ["dev.pdf", "chef.txt"]
    assert {r["filename"] for r in body["rejected"]} == {"virus.exe", "broken.pdf"}


def test_rank_files_with_nothing_readable(client):
    files = [("files", ("a.exe", b"x", "application/octet-stream"))]
    response = client.post("/api/v1/rank/files", data={"job_description": JOB}, files=files)
    assert response.status_code == 422


def test_metrics_and_frontend(client):
    rank_resp = client.post("/api/v1/rank", json={"job_description": JOB, "top_k": 3})
    assert rank_resp.status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "resume_screener_http_requests_total" in response.text
    assert "resume_screener_operation_seconds" in response.text
    trailing = client.get("/metrics/")
    assert trailing.status_code == 200
    assert "resume_screener_operation_seconds" in trailing.text
    assert "Resume Screening Assistant" in client.get("/").text


def test_degraded_mode_without_models(degraded_client):
    ready = degraded_client.get("/api/v1/ready").json()
    assert ready["ready"] is False and len(ready["warnings"]) == 2
    response = degraded_client.post("/api/v1/classify", json={"text": CHEF_CV})
    assert response.status_code == 503 and response.json()["error"] == "model_not_ready"
    assert degraded_client.post("/api/v1/rank", json={"job_description": JOB}).status_code == 503
    payload = {
        "job_description": JOB,
        "resumes": [{"id": "chef", "text": CHEF_CV}, {"id": "dev", "text": PY_CV}],
    }
    body = degraded_client.post("/api/v1/rank", json=payload).json()
    assert body["results"][0]["resume_id"] == "dev"
    assert body["weights"] == {"bm25": 0.5, "tfidf": 0.5}
    assert degraded_client.get("/api/v1/model").json()["classifier"] is None
