from fastapi.testclient import TestClient
import pytest

from app.api.main import app


class SmokePipeline:
    def __init__(self) -> None:
        self.seen_filters: list[str | None] = []

    def get_available_sources(self) -> list[str]:
        return ["NEP_Final_English_0.pdf", "gdpfs.pdf"]

    def answer_question(self, question: str, source_filter: str | None = None) -> dict:
        self.seen_filters.append(source_filter)
        active_sources = source_filter or "NEP_Final_English_0.pdf"
        page = 12 if active_sources == "gdpfs.pdf" else 35
        return {
            "question": question,
            "answer": f"Grounded response from {active_sources} [Page {page}.]",
            "sources": [
                {
                    "chunk_id": f"{active_sources}_p{page}_c0",
                    "source": active_sources,
                    "page_number": page,
                    "reranker_score": 0.91,
                    "excerpt": f"Sample passage from {active_source} on page {page}."
                }
            ],
            "citation_validation": {
                "cited_pages": [page],
                "retrieved_pages": [page],
                "valid_citations": [page],
                "invalid_citations": [],
                "is_valid": True,
                "retries_used": 0,
                "warning": None,
            },
        }

    def close(self) -> None:
        pass



@pytest.fixture(autouse=True)
def smoke_patch_pipeline(monkeypatch):
    stub = SmokePipeline()
    monkeypatch.setattr(
        "app.retrieval.pipeline.PolicyRetrievalPipeline",
        lambda *args, **kwargs: stub,
    )
    return stub


def test_smoke_health_documents_and_source_filter(smoke_pipeline):
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        doc_res = client.get("/documents")
        assert doc_res.status_code == 200
        documents = doc_res.json()["documents"]
        assert "NEP_Final_English_0.pdf" in documents
        assert "gdpfs.pdf" in documents

        for target_doc in ["NEP_Final_English_0.pdf", "gdpfs.pdf"]:
            ask_res = client.post(
                "/ask",
                json={"question": "Summarize core scope", "source_filter": target_doc},
            )
            assert ask_res.status_code == 200
            payload = ask_res.json()
            assert payload["sources"]
            assert all(item["source"] == target_doc for item in payload["sources"])

        all_res = client.post("/ask", json={"question": "Summarize core scope"})
        assert all_res.status_code == 200
        assert smoke_pipeline.seen_filters == [
            "NEP_Final_English_0.pdf",
            "gdpfs.pdf",
            None,
        ]

