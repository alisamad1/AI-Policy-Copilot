import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
def main():
    project_root = Path(__file__).resolve().parents[2]
    chunks_path = project_root / "data/processed/chunks.json"
    with open(chunks_path,'r', encoding = 'utf-8') as file:
        chunks = json.load(file)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    tokenizer = model.tokenizer
    max_length = model.max_seq_length
    token_lengths = []
    for chunk in chunks:
        tokens = tokenizer(
            chunk["text"],
            add_special_tokens = True,
            truncation = False
        )['input_ids']
        token_lengths.append(len(tokens))
    total = len(token_lengths)
    exceeding = sum(length > max_length for length in token_lengths)
    print("\n================ TOKEN LENGTH REPORT ========================")
    print(f"Total chunks: {total}")
    print(f"Model Maximum sequence length: {max_length}")
    print(f"Chunks within limit: {total-exceeding}")
    print(f"Chunks exceeding limit: {exceeding}")
    print(f"Longest chunk: {max(token_lengths)} tokens")
    print(f"Average chunk length: {sum(token_lengths) / total: 2f} tokens")
    print("\n First 10 chunk token lengths: ")
    print(token_lengths[:10])

if __name__ == "__main__":
    main()
