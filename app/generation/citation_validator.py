import re
from typing import Any


class CitationValidator:
    """Validates [Page X] citations in generated 
    answers against retrieved documents."""

    CITATION_BLOCK_PATTERN = re.compile(
        r"\[Pages?\s+([^\]]+)\]", re.IGNORECASE
        )
    PAGE_NUMBER_PATTERN = re.compile(r"\b(\d+)\b")

    def extracted_cited_pages(self, answer: str) -> list[int]:
        if not isinstance(answer, str) or not answer.strip():
            return []

        cited_pages: list[int] = []
        seen: set[int] = set()

        for block_match in self.CITATION_BLOCK_PATTERN.finditer(answer):
            block_content = block_match.group(1)
            for num_match in self.PAGE_NUMBER_PATTERN.finditer(block_content):
                page_num = int(num_match.group(1))
                if page_num not in seen:
                    seen.add(page_num)
                    cited_pages.append(page_num)
        return cited_pages

    def extract_retrieved_pages(
            self, documents: list[dict[str, Any]]) -> list[int]:
        if not documents:
            return []

        retrieved_pages: list[int] = []
        seen: set[int] = set()

        for doc in documents:
            raw_page = doc.get("page_number")
            if raw_page is None or isinstance(raw_page, bool):
                continue
            try:
                page_num = int(raw_page)
            except (ValueError, TypeError):
                continue

            if page_num not in seen:
                seen.add(page_num)
                retrieved_pages.append(page_num)

        return retrieved_pages

    def validate(
            self, answer: str, documents: list[dict[str, Any]]
            ) -> dict[str, Any]:
        cited_pages = self.extracted_cited_pages(answer)
        retrieved_pages = self.extract_retrieved_pages(documents)
        retrieved_set = set(retrieved_pages)

        valid_citations = [p for p in cited_pages if p in retrieved_set]
        invalid_citations = [p for p in cited_pages if p not in retrieved_set]

        is_valid = len(invalid_citations) == 0 and (
            len(cited_pages) > 0 or len(retrieved_pages) == 0
        )

        return {
            "cited_pages": cited_pages,
            "retrieved_pages": retrieved_pages,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "is_valid": is_valid,
        }
