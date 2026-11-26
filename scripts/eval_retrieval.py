"""Measure retrieval quality: vector search alone vs. vector search + reranker.

Also checks the two cutoffs in settings (min_score and rerank_min_score).

Run from the project root:
    python -m scripts.eval_retrieval
"""

from app.config import settings
from app.retrieval.retriever import retrieve

TOP_K = 3

# (question, acceptable words in a matching topic title)
IN_DOMAIN = [
    ("What does a high A1C mean?", ["A1C", "Diabetes"]),
    ("high blood sugar test", ["A1C", "Diabetes", "Glucose"]),
    ("how can I lower my cholesterol", ["Cholesterol"]),
    ("how to lower bad LDL", ["Cholesterol"]),
    ("warning signs of a heart attack", ["Heart Attack"]),
    ("chest pain spreading to my left arm", ["Heart Attack", "Chest Pain", "Angina"]),
    ("why am I always thirsty and urinating a lot", ["Diabetes"]),
    ("trouble breathing and wheezing at night", ["Asthma", "COPD", "Breathing"]),
    ("my tummy hurts after eating", ["Indigestion", "Ulcer", "Stomach", "Abdominal"]),
    ("sudden weakness on one side of the face", ["Stroke"]),
    # Vague, everyday wording: these set the lower edge for real questions.
    ("I feel tired all the time", ["Fatigue"]),
    ("how much water should I drink a day", ["Water", "Dehydration"]),
    ("is it bad to crack my knuckles", ["Hand", "Finger", "Joint", "Arthritis"]),
    ("my kid has a fever what do I do", ["Fever"]),
    ("itchy red rash on arms", ["Rash", "Eczema", "Hives"]),
]

OUT_OF_DOMAIN = [
    "how do I fix my car engine",
    "best pizza recipe",
    "who won the football world cup",
    "python list comprehension example",
    "what is the capital of France",
    # Off-topic but full of health words: these set the upper edge for junk.
    "best running shoes to buy",
    "write me a poem about the heart",
    "how to train my dog",
]


def title_matches(title: str, expected: list[str]) -> bool:
    return any(word.lower() in title.lower() for word in expected)


def match_rank(hits: list[dict], expected: list[str]) -> int | None:
    """1-based position of the first correct hit, or None if missing."""
    return next((i + 1 for i, h in enumerate(hits) if title_matches(h["title"], expected)), None)


def raw(query: str, use_reranker: bool) -> list[dict]:
    """Hits with both cutoffs turned off, so we see the real scores."""
    return retrieve(query, TOP_K, use_reranker, min_score=0.0, rerank_min_score=float("-inf"))


def short(hits: list[dict]) -> str:
    return " | ".join(f"{h['title'][:24]} {h.get('rerank_score', h['score']):.2f}" for h in hits)


def main() -> None:
    vector_ranks, rerank_ranks = [], []
    correct_vector, correct_rerank = [], []

    print(f"IN-DOMAIN QUESTIONS (rank of the correct topic in the top {TOP_K})")
    print("-" * 70)
    for query, expected in IN_DOMAIN:
        vector_hits, rerank_hits = raw(query, False), raw(query, True)
        v, r = match_rank(vector_hits, expected), match_rank(rerank_hits, expected)
        vector_ranks.append(v)
        rerank_ranks.append(r)
        if v:
            correct_vector.append(vector_hits[v - 1]["score"])
        if r:
            correct_rerank.append(rerank_hits[r - 1]["rerank_score"])

        print(f"{query}")
        print(f"   vector:   {v or 'MISSED'}   {short(vector_hits)}")
        print(f"   reranked: {r or 'MISSED'}   {short(rerank_hits)}")

    print("\nOUT-OF-DOMAIN QUESTIONS (nothing relevant should come back)")
    print("-" * 70)
    junk_vector, junk_rerank = [], []
    for query in OUT_OF_DOMAIN:
        vector_hits, rerank_hits = raw(query, False), raw(query, True)
        junk_vector.append(vector_hits[0]["score"])
        junk_rerank.append(rerank_hits[0]["rerank_score"])
        print(f"{query}")
        print(f"   vector:   {short(vector_hits)}")
        print(f"   reranked: {short(rerank_hits)}")

    def ranked_first(ranks): return sum(1 for x in ranks if x == 1)
    def found(ranks): return sum(1 for x in ranks if x)

    print("\nSUMMARY")
    print("-" * 70)
    print(f"{'':34s}{'vector':>10s}{'reranked':>10s}")
    print(f"{'Correct topic ranked first':34s}{ranked_first(vector_ranks):>10d}{ranked_first(rerank_ranks):>10d}   of {len(IN_DOMAIN)}")
    print(f"{f'Correct topic in top {TOP_K}':34s}{found(vector_ranks):>10d}{found(rerank_ranks):>10d}   of {len(IN_DOMAIN)}")
    print(f"{'Lowest score, correct match':34s}{min(correct_vector):>10.3f}{min(correct_rerank):>10.2f}")
    print(f"{'Highest score, irrelevant query':34s}{max(junk_vector):>10.3f}{max(junk_rerank):>10.2f}")

    # End to end with the real settings: both cutoffs and the reranker on.
    kept = sum(1 for q, e in IN_DOMAIN if match_rank(retrieve(q, TOP_K), e))
    blocked = sum(1 for q in OUT_OF_DOMAIN if not retrieve(q, TOP_K))
    print(f"\nWith current settings (min_score {settings.min_score}, "
          f"reranker {'on' if settings.rerank_enabled else 'off'}, rerank_min_score {settings.rerank_min_score}):")
    print(f"  Correct topic returned:      {kept} of {len(IN_DOMAIN)}")
    print(f"  Irrelevant queries blocked:  {blocked} of {len(OUT_OF_DOMAIN)}")


if __name__ == "__main__":
    main()
