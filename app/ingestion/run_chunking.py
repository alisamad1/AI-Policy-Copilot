import json
from pathlib import Path

from app.ingestion.chunking import chunk_pages


def main():

    input_path = Path("data/processed/extracted_pages.json")
    output_path = Path("data/processed/chunks.json")

    with open(input_path, "r", encoding="utf-8") as file:
        pages = json.load(file)
    print(f"Total pages loaded: {len(pages)}")
    chunks = chunk_pages(
        pages,
        chunk_size=1000,
        chunk_overlap=150
    )
    print(f"Total chunks generated: {len(chunks)}")
    print("\n========== CHUNK VALIDATION ==========")
    chunk_lengths = [len(chunk["text"]) for chunk in chunks]
    print(f"Total chunks: {len(chunks)}")
    print(f"Shortest chunk: {min(chunk_lengths)} characters")
    print(f"Longest chunk: {max(chunk_lengths)} characters")
    print(
        f"Average chunk length: "
        f"{sum(chunk_lengths) / len(chunk_lengths):.2f} characters"
    )
    invalid_chunks = [
        chunk for chunk in chunks
        if not all(
            chunk.get(field)
            for field in ["chunk_id", "source", "page_number", "text"]
        )
    ]
    print(f"Chunks with missing metadata: {len(invalid_chunks)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)
    print(f"\nChunks saved to: {output_path}")
    for chunk in chunks[:3]:
        print("\n------------------------------")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Text: {chunk['text'][:300]}")


if __name__ == "__main__":
    main()
