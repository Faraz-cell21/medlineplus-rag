"""Split parsed topics into chunks ready for embedding.

Run from the project root:
    python -m app.ingestion.chunker
"""

import json
import re

from app.config import settings

INPUT_FILENAME = "topics.jsonl"
OUTPUT_FILENAME = "chunks.jsonl"

# A segment ends at a sentence end or at a line break, so bullet lines
# without a period can still be split. Trailing whitespace stays attached.
SEGMENT = re.compile(r"\S.*?(?:(?<=[.!?])[ \t]+|\n+|$)")

# A final chunk smaller than this is merged into the previous one.
MIN_TAIL_WORDS = 30
TAIL_TOLERANCE = 1.2


def word_count(text: str) -> int:
    return len(text.split())


def split_source_line(summary: str) -> tuple[str, str]:
    """Separate the trailing 'NIH: ...' credit line from the summary body."""
    paragraphs = summary.split("\n\n")
    if len(paragraphs) > 1 and paragraphs[-1].startswith("NIH:"):
        return "\n\n".join(paragraphs[:-1]), paragraphs[-1]
    return summary, ""


def split_long_unit(unit: str, max_words: int) -> list[str]:
    """Split one oversized block at sentence or line ends into pieces under max_words."""
    pieces: list[str] = []
    current = ""
    current_words = 0

    for match in SEGMENT.finditer(unit):
        segment = match.group()
        words = word_count(segment)
        if current and current_words + words > max_words:
            pieces.append(current.strip())
            current, current_words = "", 0
        current += segment
        current_words += words

    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Pack paragraphs into chunks, carrying a short tail into the next chunk."""
    units: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if word_count(paragraph) > max_words:
            units.extend(split_long_unit(paragraph, max_words))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    current: list[str] = []
    current_new: list[str] = []  # units added fresh, not carried as overlap
    current_words = 0

    for unit in units:
        unit_words = word_count(unit)
        if current and current_words + unit_words > max_words:
            chunks.append("\n\n".join(current))

            # Overlap: reuse the last paragraphs of the previous chunk if short.
            carried: list[str] = []
            carried_words = 0
            for previous in reversed(current):
                previous_words = word_count(previous)
                if carried_words + previous_words > overlap_words:
                    break
                carried.insert(0, previous)
                carried_words += previous_words

            if carried_words + unit_words > max_words:
                carried, carried_words = [], 0
            current, current_words = carried, carried_words
            current_new = []

        current.append(unit)
        current_new.append(unit)
        current_words += unit_words

    if current:
        tail_new = "\n\n".join(current_new)
        if (
            chunks
            and word_count(tail_new) < MIN_TAIL_WORDS
            and word_count(chunks[-1]) + word_count(tail_new) <= max_words * TAIL_TOLERANCE
        ):
            # Tiny final piece: fold it into the previous chunk instead.
            chunks[-1] = chunks[-1] + "\n\n" + tail_new
        else:
            chunks.append("\n\n".join(current))
    return chunks


def build_chunks(topic: dict) -> list[dict]:
    body, source = split_source_line(topic["summary"])
    pieces = chunk_text(
        body, settings.chunk_max_words, settings.chunk_overlap_words
    )

    return [
        {
            "chunk_id": f"{topic['id']}-{index}",
            "topic_id": topic["id"],
            "title": topic["title"],
            "url": topic["url"],
            "groups": topic["groups"],
            "also_called": topic["also_called"],
            "source": source,
            "chunk_index": index,
            "text": piece,
            # Title prefix gives every chunk its topic context when embedded.
            "embed_text": f"{topic['title']}\n\n{piece}",
        }
        for index, piece in enumerate(pieces)
    ]


def main() -> None:
    input_path = settings.processed_data_dir / INPUT_FILENAME
    output_path = settings.processed_data_dir / OUTPUT_FILENAME

    with input_path.open(encoding="utf-8") as f:
        topics = [json.loads(line) for line in f]

    chunks = [chunk for topic in topics for chunk in build_chunks(topic)]

    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = sorted(word_count(c["text"]) for c in chunks)
    print(f"Topics: {len(topics)}")
    print(f"Chunks: {len(chunks)} (avg {len(chunks) / len(topics):.1f} per topic)")
    print(f"Words per chunk -> min: {sizes[0]}, median: {sizes[len(sizes) // 2]}, max: {sizes[-1]}")
    print(f"Saved to {output_path}")

    sample = next(c for c in chunks if c["chunk_index"] == 1)
    print(f"\nSample chunk ({sample['chunk_id']}, {sample['title']}):")
    print(sample["text"][:400])


if __name__ == "__main__":
    main()