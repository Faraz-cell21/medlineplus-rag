"""The full RAG pipeline: retrieve chunks, build the prompt, generate, attach sources."""

import re

from app.generation.llm import complete
from app.generation.prompt import NOT_FOUND, build_messages, group_by_topic
from app.retrieval.retriever import retrieve

NO_MATCH_ANSWER = (
    f"{NOT_FOUND} "
    "Try asking about a health condition, medical test or healthy habit."
)

# Matches [1], [2] and also [1, 2] in the model's answer.
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# gpt-oss models sometimes cite as 【1】 or 【1†L3】 instead of [1].
ALT_CITATION = re.compile(r"【(\d+)[^】]*】")

EMERGENCY_NOTICE = "If this is happening now, call emergency services right away."
# Words that show the model judged the question to be an emergency.
EMERGENCY = re.compile(
    r"\b(?:911|emergency services|emergency number|emergency room|"
    r"emergency department|ambulance)\b",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def retrieve_sources(question: str) -> list[dict]:
    """Find the best chunks (vector search + reranker) and merge them into numbered sources."""
    return group_by_topic(retrieve(question))


def cited_numbers(text: str) -> set[int]:
    return {int(n) for group in CITATION.findall(text) for n in group.split(",")}


def emergency_first(text: str) -> str:
    """Make sure emergency advice comes first.

    The prompt asks for this, but the model sometimes gives it only at the
    end. If the answer mentions emergency care but not in its first
    sentence, put a short notice on top.
    """
    if not EMERGENCY.search(text):
        return text
    first_sentence = SENTENCE_END.split(text.strip(), maxsplit=1)[0]
    if EMERGENCY.search(first_sentence):
        return text
    return f"{EMERGENCY_NOTICE}\n\n{text}"


def answer(question: str) -> dict:
    """Answer a question from MedlinePlus. Returns the answer and the sources it cites."""
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")

    sources = retrieve_sources(question)
    if not sources:
        # Nothing passed the similarity cutoff: skip the LLM, so it cannot make things up.
        return {"question": question, "answer": NO_MATCH_ANSWER, "sources": []}

    text = complete(build_messages(question, sources))
    text = emergency_first(ALT_CITATION.sub(r"[\1]", text))

    # Only list the sources the answer actually used.
    cited = cited_numbers(text)
    return {
        "question": question,
        "answer": text,
        "sources": [
            {"number": s["number"], "title": s["title"], "url": s["url"]}
            for s in sources
            if s["number"] in cited
        ],
    }
