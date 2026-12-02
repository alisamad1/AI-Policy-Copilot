from app.generation.answer_generator import CitationValidator


def sample_docs():
    return [
        {
            "page_number": 4,
            "chunk_id": "c_4",
            "text": "Foundational stage covers ages 3 to 8.",
        },
        {
            "page_number": 16,
            "chunk_id": "c_16",
            "text": "Vocational education starts from middle stage.",
        },
    ]


def test_valid_citations_with_retrieved_pages():
    validator = CitationValidator()
    answer = (
        "The foundational stage spans ages 3-8 [Page 4] and vocational "
        "exposure begins in middle school [Page 16]."
    )
    result = validator.validate(answer, sample_docs())

    assert result["is_valid"] is True
    assert result["invalid_citations"] == []
    assert set(result["valid_citations"]) == {4, 16}


def test_invalid_citations_outside_retrieved_pages():
    validator = CitationValidator()
    answer = (
        "NEP 2020 mandates a single national entrance exam [Page 99]."
    )
    result = validator.validate(answer, sample_docs())

    assert result["is_valid"] is False
    assert 99 in result["invalid_citations"]


def test_clean_refusal_has_no_cited_pages():
    validator = CitationValidator()
    answer = (
        "The provided NEP 2020 passages do not contain information "
        "on EV GST slab rates."
    )
    result = validator.validate(answer, sample_docs())

    assert result.get("cited_pages", []) == []
    assert result.get("invalid_citations", []) == []