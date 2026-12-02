from types import SimpleNamespace
from unittest.mock import MagicMock

from app.generation.answer_generator import CitationValidator,PolicyAnswerGenerator


def _make_generator_with_responses(
    responses: list[str],
) -> tuple[PolicyAnswerGenerator, MagicMock]:
    gen = PolicyAnswerGenerator.__new__(PolicyAnswerGenerator)
    gen.model_name = "gemini-2.5-flash"
    gen.model = 'gemini-2.5-flash'
    validator = CitationValidator()
    gen.citation_validator = validator
    gen.validator = validator

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text=text) for text in responses
    ]
    gen.client = mock_client
    return gen, mock_client


def test_single_retry_recovers_invalid_citations():
    docs = [
        {
            "page_number": 5,
            "chunk_id": "c_5",
            "text": "5+3+3+4 school structure.",
        }
    ]
    gen, mock_client = _make_generator_with_responses([
        "The structure is 5+3+3+4 [Page 88].",
        "The structure is 5+3+3+4 [Page 5].",
    ])

    result = gen.generate_grounded_answer(
        "What is the 5+3+3+4 structure?", docs, max_retries=1
    )

    assert mock_client.models.generate_content.call_count == 2
    assert "[Page 5]" in result["answer"]
    assert result["citation_validation"]["is_valid"] is True
    assert result["citation_validation"]["retries_used"] == 1


def test_fallback_after_persistent_invalid_citations():
    docs = [
        {
            "page_number": 5,
            "chunk_id": "c_5",
            "text": "5+3+3+4 school structure.",
        }
    ]
    gen, mock_client = _make_generator_with_responses([
        "The structure is 5+3+3+4 [Page 88].",
        "Still citing wrong page [Page 91].",
    ])

    result = gen.generate_grounded_answer(
        "What is the 5+3+3+4 structure?", docs, max_retries=1
    )

    assert mock_client.models.generate_content.call_count == 2
    assert result["citation_validation"]["is_valid"] is False
    assert result["citation_validation"]["warning"] is not None