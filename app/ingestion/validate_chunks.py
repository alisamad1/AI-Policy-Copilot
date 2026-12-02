import json
from pathlib import Path


def validate_chunks(chunks):
    errors = []
    warnings = []
    seen_ids = set()
    required_fields = [
        "chunk_id",
        "source",
        "page_number",
        "text"
    ]
    for index, chunk in enumerate(chunks):
        for field in required_fields:
            if field not in chunk:
                errors.append(
                    f"Chunk {index}: Missing required field '{field}'"
                )
        if any(field not in chunk for field in required_fields):
            continue
        chunk_id = chunk["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            errors.append(f"Chunk {index}: Invalid chunk ID")
        elif chunk_id in seen_ids:
            errors.append(
                f"Duplicate chunk ID: '{chunk_id}' at index {index}"
            )
        else:
            seen_ids.add(chunk_id)
        if not isinstance(chunk["source"], str) or not chunk["source"].strip():
            errors.append(f"Chunk {index}: Invalid source")
        if (
            not isinstance(chunk["page_number"], int)
            or isinstance(chunk["page_number"], bool)
            or chunk["page_number"] < 1
        ):
            errors.append(f"Chunk {index}: Invalid page number")
        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            errors.append(f"Chunk {index}: Invalid text content")
        elif len(chunk["text"]) < 50:
            warnings.append(f"Chunk {index}: Very short text")
    print("\n========== CHUNK VALIDATION ==========")
    print(f"Total chunks: {len(chunks)}")
    print(f"Unique IDs: {len(seen_ids)}")
    print(f"Total errors: {len(errors)}")
    print(f"Total warnings: {len(warnings)}")
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"- {error}")
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")
    if not errors:
        print("\nAll chunks passed validation!")
    return len(errors) == 0


def main():
    project_root = Path(__file__).resolve().parents[2]
    chunks_path = project_root / "data" / "processed" / "chunks.json"
    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)
    is_valid = validate_chunks(chunks)
    if is_valid:
        print("\nValidation completed successfully.")
    else:
        print("\nPlease fix the errors before proceeding.")


if __name__ == "__main__":
    main()
