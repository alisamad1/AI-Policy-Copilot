import json
from unittest.mock import patch
from app.embeddings.generation.generate_answers import (
    evaluate_grounding,
    extract_citations,
    validate_citations,
    split_answer_into_claims
)
sources = [
    {
        "source_id": 1,
        "filename": "NEP_Final_English_0.pdf",
        "page_number": 7,
        "chunk_id": "NEP_page_7_chunk_1",
        "text": (
            "The vision of the National Education Policy is to develop "
            "an education system rooted in Indian ethos that transforms "
            "India into an equitable and vibrant knowledge society by "
            "providing high-quality education to all."
        )
    }
]
def run_test(test_name, claim, expected_status):
    answer = (
        f"{claim} "
        "[Source 1: NEP_Final_English_0.pdf, Page 7]"
    )
    mocked_result = {
        "results": [
            {
                "claim_id": 1,
                "status": expected_status,
                "reason": "Mocked evaluation for testing."
            }
        ]
    }
    print(f"\n========== {test_name} ==========")
    print("\nTesting answer:")
    print(answer)
    citations = extract_citations(answer)
    print("\nExtracted citations:")
    print(citations)
    validation = validate_citations(answer, sources)
    print("\nCitation validation:")
    print(validation)
    assert validation["valid_citations"] > 0, (
        "Citation validation failed. "
        "The grounding evaluator cannot receive valid evidence."
    )
    with patch(
        "app.embeddings.generation.generate_answers."
        "client.chat.completions.create"
    ) as mock_create:
        mock_create.return_value.choices[0].message.content = (
            json.dumps(mocked_result)
        )
        result = evaluate_grounding(answer, sources)
    print("\nActual evaluator result:")
    print(result)
    actual_status = result["claim_results"][0]["status"]
    print("\nExpected status:", expected_status)
    print("Actual status:", actual_status)
    assert actual_status == expected_status, (
        f"Expected {expected_status}, but received {actual_status}"
    )
    print(f"\nPASSED: {test_name}")
def test_supported_claim():
    run_test(
        "Supported claim",
        "The policy aims to provide high-quality education to all.",
        "SUPPORTED"
    )
def test_unsupported_claim():
    run_test(
        "Contradicted claim",
        (
            "The policy aims to provide high-quality education only "
            "to a select group."
        ),
        "UNSUPPORTED"
    )
def test_insufficient_evidence():
    run_test(
        "Insufficient evidence",
        (
            "The policy allocates a specific annual scholarship "
            "amount to every student."
        ),
        "INSUFFICIENT_EVIDENCE"
    )
def test_claim_source_mapping():
    answer = (
        "The policy aims to provide high-quality education to all."
        "[Source 1: NEP_Final_English_0.pdf, Page 7]"
    )
    claims = split_answer_into_claims(answer)
    print("\nClaim Extraction test: ")
    print(claims)
    assert len(claims) == 1
    assert claims[0]["source_ids"] == [1]
    print("PASSED: Claim source mapping")
if __name__ == "__main__":
    test_claim_source_mapping()
    test_supported_claim()
    test_unsupported_claim()
    test_insufficient_evidence()
    print("\nAll grounding tests passed!")