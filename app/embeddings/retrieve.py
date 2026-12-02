import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
class PolicyRetriever:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[2]
        self.index_path = (
            self.project_root / "data/processed/faiss_index/index.faiss"
        )
        self.metadata_path = (
            self.project_root / "data/processed/faiss_index/index_metadata.json"
        )
        print("Loading FAISS Index...")
        self.index = faiss.read_index(str(self.index_path))
        print("Loading metadata...")
        with open(self.metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)
        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS Index count does not match the metadata count."
            )
        print("Loading Sentence Transformer Model...")
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        if self.index.d != self.model.get_sentence_embedding_dimension():
            raise ValueError("Embedding Dimension Mismatch")
        print("Retriever Initialized Successfully!")
        print("Total Indexed Chunks:", self.index.ntotal)
    def retrieve(self, query, top_k=5):
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        )
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(
            query_embedding, k
        )
        results = []
        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]), start=1
        ):
            if idx == -1:
                continue
            metadata = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": float(score),
                "chunk_id": metadata["chunk_id"],
                "source": metadata["source"],
                "page_number": metadata["page_number"],
                "text": metadata["text"]
            })
        return results
def main():
    retriever = PolicyRetriever()
    print("\n============== Policy Document Retriever ==============")
    query = input("\nEnter the Policy Question: ")
    results = retriever.retrieve(query, top_k=5)
    print("\n================ Retrieval Results ====================")
    for result in results:
        print(f"\nRank: {result['rank']}")
        print(f"Similarity Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page Number: {result['page_number']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print("\nRetrieved Text:")
        print(result["text"])
        print("\n" + "-" * 60)
if __name__ == "__main__":
    main()