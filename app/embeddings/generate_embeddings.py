import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
def main():
    project_root = Path(__file__).resolve().parents[2]
    chunks_path = project_root / "data/processed/chunks.json"
    embeddings_path = project_root / "data/processed/embeddings.npy"
    metadata_path = project_root / "data/processed/metadata.json"
    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)
    print(f"Total chunks loaded: {len(chunks)}")
    if not chunks:
        raise ValueError("No chunks found in the input file.")
    texts = [chunk["text"] for chunk in chunks]
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Invalid or empty text found in chunks.")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print("\nLoading embedding model...")
    model = SentenceTransformer(model_name)
    print("Model Loaded successfully")
    print(f"Embedding dimensions: {model.get_sentence_embedding_dimension()}")
    print(f"Maximum Sequence Length: {model.max_seq_length}")
    print("\n Generating Embeddings.")
    embeddings = model.encode(
        texts,
        batch_size = 16,
        show_progress_bar = True,
        convert_to_numpy = True,
        normalize_embeddings = True
    )
    print("\n=============== Embedding Results ========================")
    print(f"Total Embeddings: {len(embeddings)}")
    print(f"Embeddings shape: {embeddings.shape}")
    np.save(embeddings_path, embeddings)
    metadata = [
        {
            "chunk_id" : chunk["chunk_id"],
            "source" : chunk["source"],
            "page_number" : chunk["page_number"],
            "text" : chunk["text"]
        }
        for chunk in chunks
    ]
    with open(metadata_path, "w", encoding = "utf-8") as file:
        json.dump(metadata, file,indent = 4, ensure_ascii = False)
    print(f"\n Embeddings Saved to {embeddings_path}")
    print(f"Metadata saved to: {metadata_path}")
    print("\n Embeddings generation completed successfully.")

if __name__ == "__main__":
    main()