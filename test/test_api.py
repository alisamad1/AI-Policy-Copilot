from fastapi.testclient import TestClient
import pytest

from app.api.main import app


class DummyPipeline:
    def __init__(self) -> None:
        self.last_source_filter: str | None = None

    def get_available_sources(self) -> list[str]:
        return ["NEP_Final_English_0.pdf", "gdpfs.pdf"]

    def answer_question(self, question: str, source_filter: str | None = None) -> dict:
        self.last_source_filter = source_filter
        if "raise" in question.lower():
            raise ValueError("Simulated Pipeline Error")
        return {
            "question": question,
            "answer": "NEP 2020 aims for 50% GER in higher education by 2035 [Page 35].",
            "sources": [
                {
                    "chunk_id": "nep_p35_c1",
                    "source": source_filter or "NEP_Final_English_0.pdf",
                    "page_number": 35,
                    "reranker_score": 0.9412,
                    "excerpt": "The aim will be to increase the Gross Enrolment Ratio in higher education to 50% by 2035.",
                }
            ],
            "citation_validation": {
                "cited_pages": [35],
                "retrieved_pages": [35],
                "valid_citations": [35],
                "invalid_citations": [],
                "is_valid": True,
                "retries_used": 0,
                "warning": None,
            },
        }   

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def patch_pipeline(monkeypatch):
    dummy = DummyPipeline()
    monkeypatch.setattr(
        "app.retrieval.pipeline.PolicyRetrievalPipeline",
        lambda *args, **kwargs: dummy,
    )
    return dummy


def test_health_documents_and_ask_endpoints_offline(patch_pipeline):
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert docs.json()["documents"] == ["NEP_Final_English_0.pdf", "gdpfs.pdf"]

        resp = client.post(
            "/ask",
            json={"question": "What is the GER target?",
                  "source_filter": "NEP_Final_English_0.pdf",
                  },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert patch_pipeline.last_source_filter == "NEP_Final_English_0.pdf"
        assert data["sources"][0]["excerpt"].startswith("The aim will be")
        assert data["citation_validation"]["valid_citations"] == [35]


def test_ask_endpoint_returns_400_on_pipeline_error():
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "please raise error"})
        assert resp.status_code == 400
        assert "simulated pipeline error" in resp.json()["detail"].lower()