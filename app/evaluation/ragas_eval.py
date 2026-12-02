import json
import os
import re
from pathlib import Path
from openai import OpenAI
from ragas.metrics.collections import AnswerRelevancy, ContextRecall
from ragas.metrics.collections import Faithfulness

from dotenv import load_dotenv
from google import genai
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, ContextRecall, Faithfulness
from sentence_transformers import SentenceTransformer

from app.retrieval.pipeline import PolicyRetrievalPipeline

NEP_EVAL_SAMPLES = [
    {
        "user_input": "What is the new 5+3+3+4 curricular and pedagogical structure in NEP 2020, and what age groups and stages does it cover?",
        "reference": (
            "NEP 2020 replaces the 10+2 structure with a 5+3+3+4 curricular and pedagogical structure covering ages 3 to 18: "
            "Foundational Stage (5 years: 3 years of Anganwadi/pre-school plus Grades 1-2, ages 3-8), "
            "Preparatory Stage (3 years: Grades 3-5, ages 8-11), "
            "Middle Stage (3 years: Grades 6-8, ages 11-14), and "
            "Secondary Stage (4 years: Grades 9-12 in two phases, ages 14-18)."
        ),
    },
    {
        "user_input": "What does NEP 2020 recommend regarding the medium of instruction and mother tongue or home language in schools?",
        "reference": (
            "NEP 2020 states that wherever possible, the medium of instruction until at least Grade 5, "
            "and preferably till Grade 8 and beyond, will be the home language, mother tongue, local language, or regional language."
        ),
    },
    {
        "user_input": "What is PARAKH in NEP 2020 and what are its main responsibilities?",
        "reference": (
            "PARAKH (Performance Assessment, Review, and Analysis of Knowledge for Holistic Development) is a proposed National Assessment Centre "
            "set up as a standard-setting body to establish norms, standards, and guidelines for student assessment and evaluation across recognized school boards, "
            "guide State Achievement Surveys, and conduct the National Achievement Survey."
        ),
    },
    {
        "user_input": "What is the target Gross Enrolment Ratio (GER) in higher education by 2035 under NEP 2020, and how many new seats will be added?",
        "reference": (
            "NEP 2020 aims to increase the Gross Enrolment Ratio in higher education including vocational education from 26.3% (2018) to 50% by 2035, "
            "adding 3.5 crore new seats to higher education institutions."
        ),
    },
    {
        "user_input": "How do the Academic Bank of Credit (ABC) and multiple entry and exit work in undergraduate programmes under NEP 2020?",
        "reference": (
            "Undergraduate degrees will be of 3 or 4 years duration with multiple exit options and appropriate certifications: "
            "a certificate after 1 year, a diploma after 2 years, a Bachelor's degree after 3 years, and a 4-year multidisciplinary Bachelor's degree (preferred, with Research option). "
            "An Academic Bank of Credit (ABC) will digitally store academic credits earned from recognized HEIs so degrees can be awarded based on accumulated credits."
        ),
    },
    {
        "user_input": "What is the Higher Education Commission of India (HECI) and what are its four independent verticals?",
        "reference": (
            "NEP 2020 proposes setting up the Higher Education Commission of India (HECI) as a single overarching umbrella body for higher education "
            "(excluding medical and legal education) with four independent verticals: "
            "NHERC for regulation, NAC for accreditation, HEGC for funding, and GEC for academic standard-setting."
        ),
    },
    {
        "user_input": "What minimum degree qualification does NEP 2020 set for school teachers by 2030, and what other B.Ed. pathways exist?",
        "reference": (
            "By 2030, the minimum degree qualification for teaching will be a 4-year integrated B.Ed. degree. "
            "Additionally, a 2-year B.Ed. programme will be offered for applicants who already hold a Bachelor's degree in a specialized subject, "
            "and a 1-year B.Ed. programme for those who have completed a 4-year multidisciplinary Bachelor's degree or a Master's degree."
        ),
    },
    {
        "user_input": "What is the target for vocational education exposure in NEP 2020 and how will it be introduced in schools?",
        "reference": (
            "NEP 2020 targets exposing at least 50% of learners through the school and higher education system to vocational education by 2025. "
            "Vocational education will be integrated starting from Grade 6, including internships and a 10-day bagless period during Grades 6-8 to intern with local vocational experts."
        ),
    },
]

UNANSWERABLE_SAMPLES = [
    {
        "user_input": "What exact CUET cut-off marks were mandated for central university admissions in 2024?",
        "reference": "The provided policy documents do not contain information about CUET cut-off marks for 2024.",
    },
    {
        "user_input": "What is the exact monthly stipend in rupees for PhD fellows under the National Research Foundation?",
        "reference": "The provided policy documents do not specify a monthly stipend amount in rupees for PhD fellows under the National Research Foundation.",
    },
    {
        "user_input": "What are the GST slab rates for electric vehicles in India?",
        "reference": "The provided policy documents do not contain information about GST slab rates for electric vehicles.",
    },
    {
        "user_input": "What is the exact budget allocation in crores for the PM SHRI Schools scheme in the 2026 Union Budget?",
        "reference": "The provided policy documents do not contain budget allocation figures from the 2026 Union Budget for PM SHRI Schools.",
    },
]

REFUSAL_PHRASES = (
    "could not find sufficient information",
    "insufficient",
    "does not contain",
    "not mentioned",
    "not specified",
    "no information",
    "not provided in the",
)


def evaluate_refusal(answer: str, citation_validation: dict) -> dict:
    lowered = answer.lower()
    refused = any(phrase in lowered for phrase in REFUSAL_PHRASES)
    cited_pages = citation_validation.get("cited_pages", [])
    has_citation_tag = bool(
        re.search(r"\[(?:Page|Source)\s*\d+", answer, flags=re.IGNORECASE)
    )
    no_hallucinated_citations = not has_citation_tag and len(cited_pages) == 0
    return {
        "refused_cleanly": refused,
        "no_hallucinated_citations": no_hallucinated_citations,
        "passed": refused and no_hallucinated_citations,
    }


class LocalMiniEmbeddings:
    """Minimal embeddings adapter reusing all-MiniLM-L6-v2 to avoid"
    extra embedding API calls."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = model_name
        self._encoder = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._encoder.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return vec.tolist()

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)

def collect_pipeline_records(pipeline: PolicyRetrievalPipeline) -> list[dict]:
    records: list[dict] = []

    for sample in NEP_EVAL_SAMPLES:
        question = sample.get("question") or sample["user_input"]
        ground_truth = sample.get("ground_truth") or sample.get("reference", "")
        answerable = sample.get("answerable", True)

        # Retrieve once so we have both chunk texts and answer/citations
        # without duplicate search
        reranked_docs = pipeline.retrieve_and_rerank(question)
        result = pipeline.answer_question(question)

        contexts = [
            doc.get("text", "")
            for doc in reranked_docs
            if isinstance(doc.get("text"), str) and doc.get("text").strip()
        ]
        citation_val = result.get("citation_validation", {})

        row = {
            "question": question,
            "reference": ground_truth,
            "answerable": answerable,
            "response": result["answer"],
            "retrieved_contexts": contexts,
            "citation_valid": citation_val.get("is_valid"),
            "retrieved_pages": [
                source.get("page_number") for source in result.get("sources", [])
            ],
        }
        if not answerable:
            row["refusal_eval"] = evaluate_refusal(result["answer"], citation_val)

        records.append(row)

    return records

def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Set GEMINI_API_KEY or GOOGLE_API_KEY in .env file before running " 
            "evaluation."
        )

    judge_model = os.getenv(
        "RAGAS_JUDGE_MODEL",
        os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    )
    openai_client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",

    )
    judge_llm = llm_factory(
        judge_model,
        provider="openai",
        client=openai_client,
        max_tokens=4096,
        temperature=0.0,
        )
    embeddings = LangchainEmbeddingsWrapper(LocalMiniEmbeddings())

    answerable_metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=embeddings, strictness=1),
        ContextRecall(llm=judge_llm),
    ]
    unanswerable_metrics = [
        Faithfulness(llm=judge_llm),
    ]

    pipeline = PolicyRetrievalPipeline()
    try:
        records = collect_pipeline_records(pipeline)

        ans_records = [r for r in records if r["answerable"]]
        unans_records = [r for r in records if not r["answerable"]]

        ans_dataset = EvaluationDataset(
            samples=[
                SingleTurnSample(
                    user_input=r["question"],
                    response=r["response"],
                    retrieved_contexts=r["retrieved_contexts"],
                    reference=r["reference"],
                )
                for r in ans_records
            ]
        )
        ans_report = evaluate(dataset=ans_dataset, metrics=answerable_metrics)
        ans_df = ans_report.to_pandas()

        unans_df = None
        if unans_records:
            unans_dataset = EvaluationDataset(
                samples=[
                    SingleTurnSample(
                        user_input=r["question"],
                        response=r["response"],
                        retrieved_contexts=r["retrieved_contexts"],
                        reference=r["reference"],
                    )
                    for r in unans_records
                ]
            )
            unans_report = evaluate(dataset=unans_dataset, 
                                    metrics=unanswerable_metrics)
            unans_df = unans_report.to_pandas()
            for idx, r in enumerate(unans_records):
                for k, v in r["refusal_eval"].items():
                    unans_df.loc[idx, k] = v
    finally:
        pipeline.close()
        openai_client.close()

    print("\n========= ANSWERABLE RAGAS SUMMARY ===============")
    print(ans_report)
    if unans_df is not None:
        print("\n========= UNANSWERABLE REFUSAL & FAITHFULNESS ======")
        print(unans_df[["user_input", "faithfulness", "refused_cleanly", 
                        "no_hallucinated_citations", "passed"]])

    out_dir = Path("data/processed/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ragas_results.json"
    payload = {
        "answerable": ans_df.to_dict(orient="records"),
        "unanswerable": unans_df.to_dict(orient="records") 
        if unans_df is not None else [],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
    