import os
import sys
import requests
import streamlit as st
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


API_URL = st.session_state.get("api_url", "http://127.0.0.1:8000")
DEFAULT_DOCS = ["NEP_Final_English_0.pdf", "gdpfs.pdf"]


@st.cache_data(ttl=30)
def fetch_indexed_documents(api_url: str) -> list[str]:
    try:
        resp = requests.get(f"{api_url}/documents", timeout=3)
        if resp.ok:
            docs = resp.json().get("documents") or []
            return [str(d) for d in docs if d]
    except requests.RequestException:
        pass
    return DEFAULT_DOCS


with st.sidebar:
    st.header("Document Filter")
    available_docs = fetch_indexed_documents(API_URL)
    options = ["All Documents"] + [doc for doc in available_docs if doc != "All Documents"]
    
    selected_doc = st.selectbox(
        "Search within policy document",
        options=options,
        index=0,
    )
    source_filter = None if selected_doc == "All Documents" else selected_doc

API_BASE_URL = os.getenv(
    "POLICY_API_URL",
    st.session_state.get("api_url", "http://127.0.0.1:8000"),
    ).rstrip("/")
DEFAULT_DOCS = ["NEP_Final_English_0.pdf", "gdpfs.pdf"]

st.set_page_config(page_title="AI Policy Copilot - NEP 2020", layout="wide")
st.title("AI Policy Copilot (NEP 2020)")
st.caption("Streamlit UI connected to FastAPI (FAISS + BM25 + Cross-Encoder + Gemini)")


def ask_api(question: str, doc_filter: str | None = None) -> dict:
    payload: dict[str, object] = {"question": question}
    if doc_filter:
        payload["source_filter"] = doc_filter
    resp = requests.post(f"{API_BASE_URL}/ask", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def render_result_meta(meta: dict) -> None:
    val = meta.get("citation_validation", {})
    sources = meta.get("sources", [])

    if val.get("warning"):
        st.warning(val["warning"])
    elif val.get("valid_citations"):
        st.success(f"Verified Citations: Pages {val['valid_citations']}")

    if sources:
        with st.expander("Retrieved Policy Passages & Reranker Scores: "):
            for idx, src in enumerate(sources, start=1):
                score = src.get("reranker_score")
                score_str = f"{round(score, 4)}" if isinstance(score, (int, float)) else "N/A"
                st.markdown(
                    f"- **Page {src['page_number']}** (`{src['chunk_id']}`) "
                    f"— Rerank Score: `{score_str}`"
                )
                excerpt = (src.get("excerpt") or "").strip()
                if excerpt:
                    st.markdown(f"> {excerpt}")
                if idx < len(sources):
                    st.divider()


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            render_result_meta(msg["meta"])

if prompt := st.chat_input("Ask a question about NEP 2020...."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Querying FastAPI policy backend..."):
            try:
                result = ask_api(prompt)
                answer = result["answer"]
                st.markdown(answer)
                render_result_meta(result)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "meta": result,
                    }
                )
            except requests.ConnectionError:
                err_msg = (
                    f"Could not connect to FastAPI at {API_BASE_URL}. "
                    "Make sure Uvicorn is running first."
                )
                st.error(err_msg)
            except requests.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(
                    f"API error ({exc.response.status_code if exc.response else 'HTTP'}): {detail}"
                )
            except requests.RequestException as exc:
                st.error(f"Request Failed: {exc}")
