from app.embeddings.retrieve import PolicyRetriever

class VectorRetriever:
    def __init__(self):
        print("Initializing Vector Retriever: ")
        self.retriever = PolicyRetriever()
        print("Vector Retriever Initialized Successfully")
    def retrieve(self,query,top_k=5):
        results = self.retriever.retrieve(
            query=query,
            top_k=top_k
        )
        return results