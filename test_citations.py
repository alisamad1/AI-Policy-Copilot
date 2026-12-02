from app.embeddings.generation.generate_answers import validate_citations
sources = [
    {
        "source_id": 1,
        "filename": "NEP_Final_English_0.pdf",
        "page_number": 7,
        "chunk_id": "NEP_page_7_chunk_1"
    },
    {
        "source_id": 2,
        "filename": "NEP_Final_English_0.pdf",
        "page_number": 5,
        "chunk_id": "NEP_page_5_chunk_1"
    }
]
test_cases = [
    {
        "name": "Valid citation",
        "answer": (
            "NEP aims to provide quality education "
            "[Source 1: NEP_Final_English_0.pdf, Page 7]"
        ),
        "expected": "PASSED"
    },
    {
        "name": "Nonexistent source",
        "answer": (
            "NEP aims to provide quality education "
            "[Source 5: NEP_Final_English_0.pdf, Page 7]"
        ),
        "expected": "INVALID_CITATIONS"
    },
    {
        "name": "Incorrect page",
        "answer": (
            "NEP aims to provide quality education "
            "[Source 1: NEP_Final_English_0.pdf, Page 99]"
        ),
        "expected": "INVALID_CITATIONS"
    },
    {
        "name": "Incorrect document",
        "answer": (
            "NEP aims to provide quality education "
            "[Source 1: Fake_Document.pdf, Page 7]"
        ),
        "expected": "INVALID_CITATIONS"
    },
    {
        "name": "No citation",
        "answer": "NEP aims to provide quality education.",
        "expected": "NO_CITATIONS"
    }
]
print("\n========== CITATION UNIT TESTS ==========\n")
passed = 0
for test in test_cases:
    result = validate_citations(
        test["answer"],
        sources
    )
    actual = result["validation_status"]
    success = actual == test["expected"]
    if success:
        passed += 1
    print(f"Test: {test['name']}")
    print(f"Expected: {test['expected']}")
    print(f"Actual: {actual}")
    print(f"Result: {'PASS' if success else 'FAIL'}")
    print("-" * 45)
print(f"\nTests passed: {passed}/{len(test_cases)}")
