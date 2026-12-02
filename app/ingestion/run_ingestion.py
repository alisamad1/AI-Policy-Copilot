import json
from pathlib import Path

from app.ingestion.pdf_loader import extract_pdf_pages


def main():
    raw_dir = Path("data/raw")
    pdf_paths = sorted(raw_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF Files found in {raw_dir}")

    all_pages: list[dict] = []
    for pdf_path in pdf_paths:
        pages = extract_pdf_pages(str(pdf_path))
        print(f"Extracted {len(pages)} pages from {pdf_path.name}")
        for page in pages:
            page.setdefault("source", pdf_path.name)
        all_pages.extend(pages)

    print(f"\nTotal pages extracted: {len(all_pages)}")
    output_path = Path("data/processed/extracted_pages.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_pages, file, indent=4, ensure_ascii=False)
    print(f"Extraction saved to: {output_path}")


if __name__ == "__main__":
    main()
