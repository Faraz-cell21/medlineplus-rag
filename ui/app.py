"""Streamlit UI for MedlinePlus RAG. It only talks to the FastAPI backend over HTTP.

Start the API first, then the UI, both from the project root:
    uvicorn app.main:app
    streamlit run ui/app.py
"""

import os
import re
from pathlib import Path

import httpx
import streamlit as st
from dotenv import dotenv_values

# Read only API_URL from .env, so the UI never loads secrets like the Groq key.
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
API_URL = (
    os.getenv("API_URL") or dotenv_values(ENV_FILE).get("API_URL") or "http://127.0.0.1:8000"
).rstrip("/")

EXAMPLES = [
    "What does a high A1C mean?",
    "How can I lower my cholesterol?",
    "Warning signs of a heart attack",
]

CITATION = re.compile(r"\[(\d+)\]")


class ApiError(Exception):
    """The API could not be reached or returned an error. The message is for the user."""


def call_api(method: str, path: str, payload: dict | None = None) -> dict:
    try:
        response = httpx.request(method, f"{API_URL}{path}", json=payload, timeout=60)
    except httpx.HTTPError as e:
        raise ApiError(f"Can't reach the API at {API_URL}.") from e

    if response.status_code != 200:
        detail = response.json().get("detail", response.text)
        if isinstance(detail, list):  # 422: a list of validation problems
            detail = "; ".join(item["msg"] for item in detail)
        raise ApiError(detail)
    return response.json()


@st.cache_data(ttl=10, show_spinner=False)
def fetch_health() -> dict:
    # Streamlit does not cache a call that raises, so a failed check is retried next time.
    return call_api("GET", "/health")


def get_health() -> dict | None:
    try:
        return fetch_health()
    except ApiError:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def get_chunks(question: str) -> list[dict]:
    return call_api("POST", "/search", {"question": question})["hits"]


def link_citations(answer: str, sources: list[dict]) -> str:
    """Turn [1] in the answer into a link to that source's MedlinePlus page."""
    urls = {s["number"]: s["url"] for s in sources}
    # Streamlit reads $...$ as math, so escape dollar signs first.
    text = answer.replace("$", r"\$")

    def to_link(match: re.Match) -> str:
        number = int(match.group(1))
        return f"[\\[{number}\\]]({urls[number]})" if number in urls else match.group(0)

    return CITATION.sub(to_link, text)


def use_example(question: str) -> None:
    st.session_state.question = question
    st.session_state.run = True


def show_sidebar(health: dict | None) -> bool:
    """Draw the sidebar. Returns whether to show the retrieved chunks."""
    with st.sidebar:
        st.header("Status")
        if health is None:
            st.error(f"API not reachable at {API_URL}")
        else:
            st.success(f"API connected: {health['chunks_indexed']:,} chunks indexed")
            st.caption(
                f"Reranker: {'on' if health['reranker_enabled'] else 'off'} · "
                f"LLM: {'ready' if health['llm_configured'] else 'no API key'}"
            )

        st.header("Learning mode")
        show_chunks = st.toggle(
            "Show retrieved chunks",
            help="See the chunks search found and their scores: what the LLM was given.",
        )

        st.header("About")
        st.caption(
            "Answers are written by an AI model using only MedlinePlus health topics. "
            "Each question is answered on its own, without memory of earlier ones."
        )
    return show_chunks


def show_answer(result: dict) -> None:
    st.markdown(link_citations(result["answer"], result["sources"]))
    if result["sources"]:
        st.markdown("**Sources**")
        for source in result["sources"]:
            st.markdown(f"[{source['number']}] [{source['title']}]({source['url']})")


def show_chunks(question: str) -> None:
    try:
        hits = get_chunks(question)
    except ApiError as e:
        st.error(str(e))
        return

    with st.expander(f"Retrieved chunks ({len(hits)})", expanded=True):
        if not hits:
            st.write("No chunk passed the score cutoffs, so the LLM was not called.")
        for rank, hit in enumerate(hits, start=1):
            scores = f"vector {hit['score']:.3f}"
            if hit["rerank_score"] is not None:
                scores += f" · rerank {hit['rerank_score']:.1f}"
            st.markdown(f"**{rank}. {hit['title']}** (chunk {hit['chunk_index']}) · {scores}")
            st.text(hit["text"])


def main() -> None:
    st.set_page_config(page_title="Ask MedlinePlus", page_icon="🩺")
    health = get_health()
    chunks_on = show_sidebar(health)

    st.title("Ask MedlinePlus")
    st.caption("Answers come only from MedlinePlus health topics, with a link to every source.")
    st.warning(
        "This is general health information, not medical advice. "
        "In an emergency, call your local emergency number right away."
    )

    if health is None:
        st.error(f"Can't reach the API at {API_URL}. Start it from the project root with:")
        st.code("uvicorn app.main:app", language="bash")
        st.stop()
    if health["chunks_indexed"] == 0:
        st.error("The search index is empty. Build it from the project root with:")
        st.code("python -m scripts.build_index", language="bash")
        st.stop()
    if not health["llm_configured"]:
        st.info("No GROQ_API_KEY is set, so answers are off. Search still works in learning mode.")

    with st.form("ask"):
        question = st.text_input(
            "Your question",
            key="question",
            max_chars=500,
            placeholder="e.g. What are the warning signs of a stroke?",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    st.caption("Or try one:")
    for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        column.button(example, on_click=use_example, args=(example,), use_container_width=True)

    if (submitted or st.session_state.pop("run", False)) and question.strip():
        with st.spinner("Searching MedlinePlus and writing an answer..."):
            try:
                st.session_state.last = call_api("POST", "/ask", {"question": question})
            except ApiError as e:
                st.session_state.pop("last", None)
                st.error(str(e))

    # Keep the last answer on screen when the page reruns, e.g. after a toggle.
    last = st.session_state.get("last")
    if last:
        st.divider()
        st.subheader(last["question"])
        show_answer(last)
        if chunks_on:
            show_chunks(last["question"])

    st.divider()
    st.caption(
        "Health information from [MedlinePlus.gov](https://medlineplus.gov), "
        "National Library of Medicine. This app is a learning project and is not "
        "affiliated with or endorsed by the NLM."
    )


main()
