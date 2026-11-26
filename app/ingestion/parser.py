"""Parse the MedlinePlus Health Topics XML into clean English topic records.

Run from the project root:
    python -m app.ingestion.parser
"""

import json
import re
from pathlib import Path

from lxml import etree, html

from app.config import settings

OUTPUT_FILENAME = "topics.jsonl"


def latest_raw_file() -> Path:
    files = sorted(settings.raw_data_dir.glob("mplus_topics_*.xml"))
    if not files:
        raise FileNotFoundError(
            "No XML found in data/raw/. Run: python -m scripts.download_data"
        )
    return files[-1]


def inner_markup(element: etree._Element) -> str:
    """Return everything inside an element as a string.

    Works whether the HTML is stored as escaped text or as real child tags.
    """
    parts = [element.text or ""]
    parts.extend(etree.tostring(child, encoding="unicode") for child in element)
    return "".join(parts)


def html_to_text(markup: str) -> str:
    """Convert a summary's HTML into readable plain text, keeping list items."""
    if not markup.strip():
        return ""

    root = html.fragment_fromstring(markup, create_parent="div")

    for item in root.iter("li"):
        item.text = "- " + (item.text or "").lstrip()
    for block in root.iter("p", "li", "ul", "ol"):
        block.tail = "\n" + (block.tail or "")

    text = root.text_content()
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)

    # Keep bullet lists together: no blank line before or between "- " items.
    text = re.sub(r"\n{2,}(?=- )", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def texts(topic: etree._Element, tag: str) -> list[str]:
    return [
        " ".join("".join(el.itertext()).split())
        for el in topic.findall(tag)
        if "".join(el.itertext()).strip()
    ]


def parse_topic(topic: etree._Element) -> dict:
    summary_el = topic.find("full-summary")
    summary = html_to_text(inner_markup(summary_el)) if summary_el is not None else ""

    return {
        "id": topic.get("id"),
        "title": topic.get("title"),
        "url": topic.get("url"),
        "meta_desc": topic.get("meta-desc") or "",
        "also_called": texts(topic, "also-called"),
        "groups": texts(topic, "group"),
        "mesh_terms": [
            " ".join(d.text.split())
            for d in topic.findall("mesh-heading/descriptor")
            if d.text
        ],
        "related_topics": texts(topic, "related-topic"),
        "summary": summary,
    }


def parse_file(xml_path: Path) -> tuple[list[dict], dict]:
    """Stream through the XML, keep English topics that have a summary."""
    records: list[dict] = []
    stats = {"total": 0, "non_english": 0, "empty_summary": 0}

    for _, topic in etree.iterparse(str(xml_path), tag="health-topic"):
        stats["total"] += 1

        if topic.get("language") != "English":
            stats["non_english"] += 1
        else:
            record = parse_topic(topic)
            if record["summary"]:
                records.append(record)
            else:
                stats["empty_summary"] += 1

        # Free memory: the file is large, so release each topic once handled.
        topic.clear()
        while topic.getprevious() is not None:
            del topic.getparent()[0]

    return records, stats


def save_jsonl(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    xml_path = latest_raw_file()
    print(f"Parsing {xml_path.name}")

    records, stats = parse_file(xml_path)
    output_path = settings.processed_data_dir / OUTPUT_FILENAME
    save_jsonl(records, output_path)

    print(f"Topics in file:      {stats['total']}")
    print(f"Skipped (non-English): {stats['non_english']}")
    print(f"Skipped (no summary):  {stats['empty_summary']}")
    print(f"Saved {len(records)} English topics to {output_path}")

    if records:
        sample = records[0]
        print("\nSample record:")
        print(f"  title:    {sample['title']}")
        print(f"  groups:   {sample['groups']}")
        print(f"  summary:  {sample['summary'][:300]}...")


if __name__ == "__main__":
    main()