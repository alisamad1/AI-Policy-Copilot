
from sentence_transformers import CrossEncoder


class PolicyReranker:

    def __init__(self):
        print("Loading Cross-Encoder Model...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Cross-Encoder Model Loaded Successfully!")

    def rerank(self, query, documents, top_k=5):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if not documents:
            return []

        # Prepare query-document pairs
        pairs = [
            [query, document["text"]]
            for document in documents
        ]

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        # Attach reranking scores
        reranked_results = []

        for document, score in zip(documents, scores):

            result = document.copy()

            result["rerank_score"] = float(score)

            reranked_results.append(result)

        # Sort by cross-encoder relevance score
        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # Assign new ranks
        for rank, result in enumerate(
            reranked_results[:top_k], start=1
        ):
            result["rank"] = rank

        return reranked_results[:top_k]
