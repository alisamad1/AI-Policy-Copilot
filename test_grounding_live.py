from app.embeddings.generation.generate_answers import evaluate_grounding
sources = [
    { 
        "source_id": 1,
        "filename": "NEP_Final_English_0.pdf",
        "page_number": 7,
        "chunk_id": "NEP_page_7_chunk_1",
        "text": (
            "The vision of the National Education Policy is to develop"
            "an education system rooted in Indian ethos that transforms"
            "India into an equitable and vibrant knowledge society by "
            "providing high-quality education to all"
            )
        }
    ]
citation = "[Source 1: NEP_Final_English_0.pdf.Page 7]"
def run_live_test(test_name, claim, expected_status):
    answer = f"{claim} {citation}"
    print("\n" + "=" * 60)
    print(test_name)
    print("=" * 60)
    print("\nClaim:")
    print(claim)
    print("\nCalling Gemini API....")
    try:
        result = evaluate_grounding(answer, sources)
        print(result)
        if result["error"]:
            print("\nEvaluation Error:", result["error"])
            return
        if not result["claim_results"]:
            print("\nNo claim results returned.")
            return
        actual_status = result["claim_results"][0]["status"]
        reason = result["claim_results"][0]["reason"]
        print("\nExpected:", expected_status)
        print("Actual:", actual_status)
        print("Reason:", reason)
        if actual_status == expected_status:
            print("\n RESULT: PASSED")
        else:
            print("\nLIVE TEST FAILED:")
    except Exception as error:
        print("\nLIVE TEST FAILED:")
        print(error)
def test_supported_claim():
    run_live_test(
        "SUPPORTED_CLAIM",
        "The policy aims to provide high-quality education to all.",
        "SUPPORTED"
    )
def test_unsupported_claim():
    run_live_test(
        "CONTRADICTED_CLAIM",
        (
            "The policy aims to provide high-quality education"
            "only to a select group."
        ),
        "UNSUPPORTED"
    )
def test_insufficient_evidence():
    run_live_test(
        "INSUFFECIENT EVIDENCE CLAIM",
        (
            "The policy specifies a fixed annual scholarship"
            "amount for every student."
        ),
        "INSUFFICIENT_EVIDENCE"
    )
if __name__ == "__main__":
    print("Starting LIVE Gemini Grounding Evaluation")
    test_supported_claim()
    test_unsupported_claim()
    test_insufficient_evidence()
    print("\n" + "=" * 60)
    print("LIVE GROUNDING EVALUATION COMPLETED")
    print("=" * 60)