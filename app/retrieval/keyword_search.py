import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[2]
        self.metadata_path = (
            self.project_root
            / "data/processed/faiss_index/index_metadata.json"
        )
        print("Loading metadata for BM25 Retriever")
        with open(self.metadata_path, 'r', encoding='utf-8') as file:
            self.metadata = json.load(file)
        if not isinstance(self.metadata, list) or not self.metadata:
            raise ValueError("Metadata is empty or invalid")
        required_fields = {
            "chunk_id",
            "source",
            "page_number",
            "text"
        }
        for index, chunk in enumerate(self.metadata):
            if not required_fields.issubset(chunk):
                raise ValueError("Missing Metadata fields in chunks")
        print("Tokenizing policy documnent chunks")
        self.tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in self.metadata
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("BM25 Retriever Initialized Successfully.")
        print("Total Indexed chunks: ", len(self.metadata))

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    def retrieve(self, query, top_k=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query Cannot be empty.")
        if top_k < 1:
            raise ValueError("Top k must be atleast 1.")
        tokenized_query = self.tokenize(query)
        if not tokenized_query:
            return []
        scores = self.bm25.get_scores(tokenized_query)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True
        )
        results = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            metadata = self.metadata[idx]
            results.append({
                "rank": len(results) + 1,
                "score": score,
                "chunk_id": metadata["chunk_id"],
                "source": metadata["source"],
                "page_number": metadata["page_number"],
                "text": metadata["text"]
            })
            if len(results) == top_k:
                break
        return results


def main():
    retriever = BM25Retriever()
    print("\n=================== BM25 Policy Retriever ======================")
    query = input("\nEnter the policy question: ")
    results = retriever.retrieve(query, top_k=5)
    print("\n =================== Retrieval Results ========================")
    if not results:
        print("No relevant keywords matches found.")
        return
    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"BM25 Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page Number: {result['page_number']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print("\nRetrieved Text: ")
        print(result["text"])
        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()