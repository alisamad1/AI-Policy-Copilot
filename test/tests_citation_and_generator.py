import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.generation import answer_generator

SAMPLE_CHUNKS = [
    {
        "chunk_id": "nep_p5_c1",
        "source": "NEP_Final_English_0.pdf",
        "page_number": 5,
        "text": "The Vision of this Policy is an education system rooted in Indian ethos.",
    },
    {
        "chunk_id": "nep_p11_c2",
        "source": "NEP_Final_English_0.pdf",
        "page_number": 11,
        "text": "The 10+2 structure will be replaced by a 5+3+3+4 curricular structure covering ages 3-18.",
    },
]


def _mock_chat_completion(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_prepare_context_formats_sources_and_ids():
    context, sources = answer_generator.prepare_context(SAMPLE_CHUNKS)
    assert "[Source 1]" in context
    assert "[Source 2]" in context
    assert len(sources) == 2
    assert sources[0]["page_number"] == 5
    assert sources[1]["chunk_id"] == "nep_p11_c2"


def test_validate_citations_passes_valid_source_and_page():
    _, sources = answer_generator.prepare_context(SAMPLE_CHUNKS)
    answer = "NEP 2020 introduces a 5+3+3+4 structure [Source 2: NEP_Final_English_0.pdf, Page 11]."
    result = answer_generator.validate_citations(answer, sources)

    assert result["validation_status"] == "PASSED"
    assert result["validation_citation"] == 1
    assert result["invalid_citations"] == 0
    assert result["cited_sources"][0]["page_number"] == 11


def test_validate_citations_catches_page_mismatch_and_unknown_sources():
    _, sources = answer_generator.prepare_context(SAMPLE_CHUNKS)
    answer = (
        "Wrong Page claim [Source 1: NEP_Final_English_0.pdf, Page 99]."
        "Fabricated Sources [Source 9: NEP_Final_English_0.pdf, Page 5]."
    )
    result = answer_generator.validate_citations(answer, sources)

    assert result["validation_status"] == "INVALID_CITATIONS"
    assert result["valid_citations"] == 0
    assert result["invalid_citations"] == 2
    reasons = [item["reason"] for item in result["invalid_citation_details"]]
    assert any("Page mismatch" in r for r in reasons)
    assert any("does not exist" in r for r in reasons)


def test_strip_citations_on_refusal_removes_leaked_tags():
    raw = (
        "The available documents do not provide sufficient information about EV GST rates."
        "[Source 1: NEP_Final_English_0.pdf, Page 5]."
    )
    cleaned = answer_generator._strip_citations_on_refusal(raw)
    assert "[Source]" not in cleaned
    assert cleaned.endswith("EV GST rates.")


def test_generate_answer_offline_mocked_gemini():
    mocked_reply = (
        "NEP 2020 replaces 10+2 with a 5+3+3+4 structure covering ages 3-18 "
        "[Source 2: NEP_Final_English_0.pdf, Page 11]."
    )
    with patch.object(
        answer_generator.client.chat.completions,
        "create",
        return_value=_mock_chat_completion(mocked_reply),
    ) as mock_create:
        result = answer_generator.generate_answer(
            "What is the 5+3+3+4 structure?",
            SAMPLE_CHUNKS,
            run_grounding_eval=False,
        )
    
    assert mock_create.call_count == 1
    assert result["citation_validation"]["validation_status"] == "PASSED"
    assert len(result["cited_sources"]) == 1
    assert result["grounding_evaluation"]["grounding_status"] == "NOT_EVALUATED"

def test_generate_answer_with_grounding_eval_mocked():
    gen_reply = "The policy vision is rooted in Indian ethos [Source 1: NEP_Final_English_0.pdf, Page 5]."
    judge_reply = json.dumps(
        {
            "results": [
                {
                    "claim_id": 1,
                    "status": "SUPPORTED",
                    "reason": "Directly stated in Source 1."
                }
            ]
        }
    )
    with patch.object(
        answer_generator.client.chat.completions,
        "create",
        side_effect=[
            _mock_chat_completion(gen_reply),
            _mock_chat_completion(judge_reply),
        ],
    ):
        result = answer_generator.generate_answer(
            "What is the vision of NEP 2020 ?",
            SAMPLE_CHUNKS,
            run_grounding_eval=True,
        )

    assert result["grounding_evaluation"]["grounding_status"] == "PASSED"
    assert result["grounding_evaluation"]["supported_claims"] == 1
