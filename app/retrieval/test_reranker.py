from app.retrieval.vector_search import VectorRetriever
from app.retrieval.keyword_search import BM25Retriever
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import PolicyReranker


def main():

    print("\n========== CROSS-ENCODER RERANKER TEST ==========")

    query = input("\nEnter your policy question: ")

    print("\nInitializing retrievers...")

    vector_retriever = VectorRetriever()
    bm25_retriever = BM25Retriever()

    print("\nRunning vector retrieval...")
    vector_results = vector_retriever.retrieve(
        query, top_k=20
    )

    print("\nRunning keyword retrieval...")
    keyword_results = bm25_retriever.retrieve(
        query, top_k=20
    )

    print("\nCombining results using RRF...")

    fusion = ReciprocalRankFusion(k=60)

    hybrid_results = fusion.fuse(
        vector_results,
        keyword_results,
        top_k=10
    )

    print("\nInitializing Cross-Encoder...")

    reranker = PolicyReranker()

    print("\nReranking hybrid results...")

    reranked_results = reranker.rerank(
        query,
        hybrid_results,
        top_k=5
    )

    print("\n========== RERANKED RESULTS ==========")

    for result in reranked_results:

        print(f"\nRank: {result['rank']}")
        print(f"Rerank Score: {result['rerank_score']:.4f}")
        print(f"Previous RRF Score: {result['rrf_score']:.6f}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page_number']}")
        print(f"\nRetrieved Text:\n{result['text']}")

        print("-" * 60)


if __name__ == "__main__":
    main()
