def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size"
        )
    all_chunks = []
    for page in pages:
        text = page["text"].strip()
        if not text:
            continue
        start = 0
        chunk_index = 1
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk = {
                    "chunk_id": (
                        f"{page['source']}_"
                        f"page_{page['page_number']}_"
                        f"chunk_{chunk_index}"
                    ),
                    "source": page["source"],
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "text": chunk_text
                }
                all_chunks.append(chunk)
                chunk_index += 1
            next_start = end - chunk_overlap
            if next_start <= start:
                next_start = end
            start = next_start
    return all_chunks
