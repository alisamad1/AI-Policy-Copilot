from app.retrieval.vector_search import VectorRetriever
from app.retrieval.keyword_search import BM25Retriever
from app.retrieval.fusion import ReciprocalRankFusion


def main():
    print("\n============== HYBRID RETRIEVAL TEST ======================")
    query = input("\nEnter the policy question:...")
    print("\nInitializing Retrievers: ")
    vector_retriever = VectorRetriever()
    bm25_retriever = BM25Retriever()
    print("\n Running FAISS Retrieval:  ")
    vector_results = vector_retriever.retrieve(query, top_k=10)
    print("\nRunning BM25 Retrieval...")
    keyword_results = bm25_retriever.retrieve(query, top_k=10)
    print("\nCombining Results using RRF....")
    fusion = ReciprocalRankFusion(k=60)
    hybrid_results = fusion.fuse(
        vector_results,
        keyword_results,
        top_k=5
    )
    print("\n============== HYBRID RESULTS ==================")
    for result in hybrid_results:
        print(f"\nRank: {result['rank']}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page_number']}")
        print(f"Retrieved Text: {result['text']}")
        print("-" * 60)


if __name__ == "__main__":
    main()
