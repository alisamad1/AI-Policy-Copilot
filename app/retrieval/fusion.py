class ReciprocalRankFusion:

    def __init__(self, k=60):

        if k < 1:
            raise ValueError("RRF constant must be at least 1.")
        self.k = k

    def fuse(self, *retrieval_lists, top_k=5):

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        fused_scores = {}
        chunk_data = {}

        for results in retrieval_lists:

            seen_in_list = set()

            for result in results:

                chunk_id = result["chunk_id"]

                if chunk_id in seen_in_list:
                    continue

                seen_in_list.add(chunk_id)

                rank = result["rank"]

                if rank < 1:
                    raise ValueError("Ranks must be at least 1.")

                rrf_score = 1 / (self.k + rank)

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0) + rrf_score
                )

                if chunk_id not in chunk_data:
                    chunk_data[chunk_id] = result.copy()

        ranked_chunks = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        fused_results = []

        for chunk_id, score in ranked_chunks[:top_k]:

            result = chunk_data[chunk_id].copy()

            result["rrf_score"] = score
            result["rank"] = len(fused_results) + 1

            fused_results.append(result)

        return fused_results