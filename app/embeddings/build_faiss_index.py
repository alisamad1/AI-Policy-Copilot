import json 
from pathlib import Path
import faiss
import numpy as np
def main():
    project_root = Path(__file__).resolve().parents[2]
    embeddings_path = (
        project_root / "data/processed/embeddings.npy"
    )
    metadata_path = (
        project_root / "data/processed/metadata.json"
    )
    index_dir = (
        project_root / "data/processed/faiss_index"
    )
    index_dir.mkdir(parents = True, exist_ok = True)
    print("Loading Embeddings...")
    embeddings = np.load(embeddings_path)
    print("Embeddings Shape:", embeddings.shape)
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")
    if embeddings.shape[0] == 0:
        raise ValueError("No Embeddings found")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain Nan or infintie Values.")
    embeddings = embeddings.astype(np.float32)
    print("\nLoading metadata...")
    with open(metadata_path, 'r', encoding = 'utf-8') as file:
        metadata = json.load(file)
    if not isinstance(metadata,list):
        raise ValueError("Expected Metadata.json to contain a list.")
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata count ({len(metadata)}) does not match"
            f"embedding count ({embeddings.shape[0]})."
        )
    print("Metadata records: ", len(metadata))
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    print("\n Building FAISS Index")
    index.add(embeddings)
    if index.ntotal != len(metadata):
        raise ValueError("FAISS index count mismatch")
    index_path = index_dir / "index.faiss"
    faiss.write_index(index,str(index_path))
    index_metadata_path = index_dir / "index_metadata.json"
    with open(index_metadata_path, 'w', encoding = 'utf-8') as file:
        json.dump(metadata, file, indent = 4, ensure_ascii = False)
    print("/n==============FAISS INDEX REPORT=============================")
    print("Total vectors indexed: ", index.ntotal)
    print("Vectors Dimension: ", dimension)
    print("Index Type: ", type(index).__name__)
    print("Similarity metric : Inner Product")
    print("Index saved: ",index_path)
    print("Metadata saved: ", index_metadata_path)
    print("/n FAISS Index Creation Successful")

if __name__ == '__main__':
    main()