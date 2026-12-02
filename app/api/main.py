from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.retrieval.pipeline import PolicyRetrievalPipeline


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    source_filter: str | None = None


class SourceItem(BaseModel):
    chunk_id: str
    source: str
    page_number: int | str
    reranker_score: float | None = None
    excerpt: str | None = None


class CitationValidationInfo(BaseModel):
    cited_pages: list[int] = []
    retrieved_pages: list[int] = []
    valid_citations: list[int] = []
    invalid_citations: list[int] = []
    is_valid: bool = True
    retries_used: int = 0
    warning: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    citation_validation: CitationValidationInfo


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.retrieval.pipeline import PolicyRetrievalPipeline

    pipeline = PolicyRetrievalPipeline()
    app.state.pipeline = pipeline
    try:
        yield
    finally:
        pipeline.close()


app = FastAPI(title="AI Policy Copilot API", lifespan=lifespan)


def get_pipeline(request: Request) -> "PolicyRetrievalPipeline":
    return request.app.state.pipeline


PipeLineDep = Annotated[Any, Depends(get_pipeline)]


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/documents")
def list_documents(pipeline: PipeLineDep) -> dict[str, list[str]]:
    if hasattr(pipeline, "get_available_sources"):
        return {"documents": pipeline.get_available_sources()}
    return {"documents": []}


@app.post("/ask", response_model=QueryResponse)
def ask_policy_question(
    payload: QueryRequest,
    pipeline: PipeLineDep,
) -> dict[str, Any]:
    try:
        return pipeline.answer_question(
            payload.question,
            source_filter=payload.source_filter,
        )
    except Exception as exc:
        print(f"/ask error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc