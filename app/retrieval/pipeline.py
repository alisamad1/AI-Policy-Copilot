from typing import Any

from app.generation.answer_generator import PolicyAnswerGenerator
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.keyword_search import BM25Retriever
from app.retrieval.reranker import PolicyReranker
from app.retrieval.vector_search import VectorRetriever


class PolicyRetrievalPipeline:

    def __init__(self):
        print("\nInitializing AI Policy Copilot.")

        self.vector_retriever = VectorRetriever()
        self.bm25_retriever = BM25Retriever()
        self.fusion = ReciprocalRankFusion()
        self.reranker = PolicyReranker()
        self.answer_generator = PolicyAnswerGenerator()

        print("\nAI Policy Copilot Initialized Successfully!")

    def get_available_sources(self) -> list[str]:
        metadata = getattr(self.bm25_retriever, "metadata", []) or []
        return sorted({
            doc["source"]
            for doc in metadata
            if isinstance(doc, dict) and doc.get("source")
        })

    def retrieve_and_rerank(
        self,
        query: str,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        normalized_filter = source_filter.strip() if isinstance(source_filter, str) else None
        if normalized_filter == "":
            normalized_filter = None

        candidate_k = 40 if normalized_filter else 20
        fusion_k = 20 if normalized_filter else 10

        print("\nRunning vector retrieval....")
        vector_results = self.vector_retriever.retrieve(
            query,
            top_k=candidate_k,
        )

        print("Running keyword retrieval....")
        keyword_results = self.bm25_retriever.retrieve(
            query,
            top_k=candidate_k,
        )

        print("Combining results using RRF...")
        hybrid_results = self.fusion.fuse(
            vector_results,
            keyword_results,
            top_k=fusion_k,
        )

        if normalized_filter:
            hybrid_results = [
                doc for doc in hybrid_results
                if doc.get("source") == normalized_filter
            ]

        if not hybrid_results:
            return []

        print("Running cross-encoder reranking...")
        reranked_results = self.reranker.rerank(
            query,
            hybrid_results,
            top_k=5,
        )

        return reranked_results

    @staticmethod
    def _format_excerpt(text: Any, max_chars: int = 600) -> str:
        try:
            limit = int(max_chars)
        except (TypeError, ValueError):
            limit = 600

        if isinstance(text, (list, tuple)):
            raw = " ".join(str(item) for item in text if item is not None)
        elif text is None:
            raw = ""
        else:
            raw = str(text)

        cleaned = " ".join(raw.split())
        if not cleaned:
            return ""

        if len(cleaned) <= limit:
            return cleaned

        truncated = cleaned[:limit]
        if " " in truncated:
            return truncated.rsplit(" ", 1)[0] + "..."
        return truncated + "..."

    def answer_question(
        self,
        query: str,
        source_filter: str | None = None,
    ) -> dict[str, Any]:
        print("\nRetrieving relevant policy passages....")
        retrieved_documents = self.retrieve_and_rerank(
            query,
            source_filter=source_filter,
        )

        if not retrieved_documents:
            return {
                "question": query,
                "answer": (
                    "I could not find sufficient information "
                    "in the available policy documents "
                    "to answer this question."
                ),
                "sources": [],
                "citation_validation": {
                    "cited_pages": [],
                    "retrieved_pages": [],
                    "valid_citations": [],
                    "invalid_citations": [],
                    "is_valid": True,
                },
            }

        print("\nGenerating grounded answer using Gemini...")
        grounded = self.answer_generator.generate_grounded_answer(
            query,
            retrieved_documents,
        )

        sources = [
            {
                "chunk_id": document["chunk_id"],
                "source": document["source"],
                "page_number": document["page_number"],
                "reranker_score": document.get(
                    "rerank_score",
                    document.get("reranker_score"),
                ),
                "excerpt": self._format_excerpt(document.get("text", "")),
            }
            for document in retrieved_documents
        ]

        return {
            "question": query,
            "answer": grounded["answer"],
            "sources": sources,
            "citation_validation": grounded["citation_validation"],
        }

    def close(self):
        self.answer_generator.close()