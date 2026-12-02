from app.generation.answer_generation import PolicyAnswerGenerator


def main():

    generator = PolicyAnswerGenerator()

    query = "What is the vision of National Education Policy 2020?"

    documents = [
        {
            "chunk_id": "test_chunk_1",
            "source": "National Education Policy 2020",
            "page_number": 7,
            "text": (
                "The vision of this Policy is to instill among "
                "the learners a deep-rooted pride in being Indian, "
                "not just in thought, but also in spirit, intellect, "
                "and deeds, as well as to develop knowledge, skills, "
                "values, and dispositions that support responsible "
                "commitment to human rights, sustainable development "
                "and living, and global well-being."
            )
        },
        {
            "chunk_id": "test_chunk_2",
            "source": "National Education Policy 2020",
            "page_number": 7,
            "text": (
                "The vision of the Policy is to develop an education "
                "system rooted in Indian ethos that contributes "
                "directly to transforming India into an equitable "
                "and vibrant knowledge society, by providing "
                "high-quality education to all."
            )
        }
    ]

    print("\nGenerating Answers....")

    answer = generator.generate_answer(
        query=query,
        documents=documents
    )

    print("=" * 70)
    print("USER QUESTION")
    print(query)

    print("\nGENERATED ANSWER")
    print(answer)
    print("=" * 70)

    generator.close()


if __name__ == "__main__":
    main()