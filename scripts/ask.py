"""Ask a question and get a cited answer (retrieval + Groq).

Run from the project root:
    python -m scripts.ask "What does a high A1C mean?"
    python -m scripts.ask "how can I lower my cholesterol" --show-prompt
"""

import argparse

from app.generation.llm import GenerationError
from app.generation.prompt import build_messages
from app.generation.rag import answer, retrieve_sources


def print_prompt(question: str) -> None:
    sources = retrieve_sources(question)
    if not sources:
        print("No chunks passed the minimum score, so the LLM will not be called.\n")
        return
    for message in build_messages(question, sources):
        print(f"===== {message['role'].upper()} =====")
        print(message["content"] + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask MedlinePlus a question.")
    parser.add_argument("question", help="Your question")
    parser.add_argument(
        "--show-prompt", action="store_true", help="Print the exact prompt sent to the LLM"
    )
    args = parser.parse_args()

    if args.show_prompt:
        print_prompt(args.question)

    try:
        result = answer(args.question)
    except GenerationError as e:
        raise SystemExit(f"Error: {e}")

    print(f"Q: {result['question']}\n")
    print(result["answer"])
    if result["sources"]:
        print("\nSources (MedlinePlus.gov):")
        for source in result["sources"]:
            print(f"  [{source['number']}] {source['title']}: {source['url']}")


if __name__ == "__main__":
    main()
