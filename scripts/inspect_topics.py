"""Print summary length statistics for the parsed topics.

Run from the project root:
    python -m scripts.inspect_topics
"""

import json
import statistics

from app.config import settings


def percentile(sorted_values: list[int], p: float) -> int:
    index = min(len(sorted_values) - 1, int(len(sorted_values) * p))
    return sorted_values[index]


def main() -> None:
    path = settings.processed_data_dir / "topics.jsonl"
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    word_counts = sorted(len(r["summary"].split()) for r in records)

    print(f"Topics: {len(records)}")
    print(f"Words per summary -> min: {word_counts[0]}, max: {word_counts[-1]}")
    print(f"Mean: {statistics.mean(word_counts):.0f}, median: {statistics.median(word_counts):.0f}")
    print(
        f"p75: {percentile(word_counts, 0.75)}, "
        f"p90: {percentile(word_counts, 0.90)}, "
        f"p99: {percentile(word_counts, 0.99)}"
    )

    # Rough rule of thumb: 1 English word is about 1.3 tokens.
    over_limit = sum(1 for w in word_counts if w * 1.3 > 256)
    print(f"Summaries likely over 256 tokens: {over_limit}")

    longest = sorted(records, key=lambda r: len(r["summary"]), reverse=True)[:5]
    print("\nLongest topics:")
    for r in longest:
        print(f"  {r['title']}: {len(r['summary'].split())} words")


if __name__ == "__main__":
    main()