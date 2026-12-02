from app.retrieval.pipeline import PolicyRetrievalPipeline


def main():
    pipeline = PolicyRetrievalPipeline()

    try:

        print("\n" + "=" * 70)
        print("        AI POLICY COPILOT")
        print("=" * 70)

        query = input("\nEnter your policy question: ")

        if not query.strip():
            print("\nQuestion cannot be empty.")
            return

        result = pipeline.answer_question(query)

        print("\n" + "=" * 70)
        print("USER QUESTION")
        print("=" * 70)

        print(result["question"])

        print("\n" + "=" * 70)
        print("GENERATED ANSWER")
        print("=" * 70)

        print(result["answer"])

        print("\n" + "=" * 70)
        print("SOURCE DOCUMENTS")
        print("=" * 70)

        for source in result["sources"]:
            print("DEBUG SOURCE:", source)
            
            print(f"\nSource: {source['source']}")
            print(f"Page: {source['page_number']}")
            print(f"Chunk ID: {source['chunk_id']}")
            print(f"Reranker Score: {source['reranker_score']:.4f}")

        print("\n" + "=" * 70)
        print("PIPELINE EXECUTION COMPLETED")
        print("=" * 70)

    finally:
        pipeline.close()


if __name__ == "__main__":
    main()