from app.generation.citation_validator import CitationValidator


def test_valid_citations():
    validator = CitationValidator()
    answer = (
        "NEP 2020 envisions a knowledge society [Page 7] and overhauls"
        "higher education [Page 35]"
    )
    docs = [
        {"page_number": 35},
        {"page_number": 7},
        {"page_number": 4},
        {"page_number": 32},
        {"page_number": 18}
    ]
    result = validator.validate(answer, docs)
    assert result == {
        "cited_pages": [7, 35],
        "retrieved_pages": [35, 7, 4, 32, 18],
        "valid_citations": [7, 35],
        "invalid_citations": [],
        "is_valid": True,
    }


def test_invalid_citation_flagged():
    validator = CitationValidator()
    answer = (
        "Vocational education targets 50% of "
        "learners [Page 7 Page 42]."
    )
    docs = [{"page_number": 7}, {"page_number": 18}]

    result = validator.validate(answer, docs)
    assert result["invalid_citations"] == [42]
    assert result["valid_citations"] == [7]
    assert result["is_valid"] is False


def test_missing_citations_when_docs_present():
    validator = CitationValidator()
    answer = "The policy promotes multidisciplinary education."
    docs = [{"page_number": 35}]

    result = validator.validate(answer, docs)
    assert result["cited_pages"] == []
    assert result["is_valid"] is False


if __name__ == "__main__":
    test_valid_citations()
    test_invalid_citation_flagged()
    test_missing_citations_when_docs_present()
    print("All citation validator tests have passed.")
