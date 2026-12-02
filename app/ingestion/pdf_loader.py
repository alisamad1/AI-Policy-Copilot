
from pathlib import Path
import pymupdf


def extract_pdf_pages(pdf_path: str) -> list[dict]:

    # Convert the input path into a Path object
    file_path = Path(pdf_path)

    # Validate whether the file exists
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Validate the file extension
    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    extracted_pages = []

    # Open the PDF document
    with pymupdf.open(file_path) as document:

        # Check whether the PDF is password protected
        if document.needs_pass:
            raise ValueError("PDF is password protected")

        # Extract text from every page
        for page_index, page in enumerate(document):

            text = page.get_text("text", sort=True)

            # Store page-level information
            page_data = {
                "source": file_path.name,
                "page_number": page_index + 1,
                "text": text.strip(),
                "total_pages": len(document)
            }

            extracted_pages.append(page_data)

    return extracted_pages
