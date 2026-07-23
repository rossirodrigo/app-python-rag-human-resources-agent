#!/usr/bin/env python
"""Chat with the ingested documents from the command line."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_core.messages import AIMessage, HumanMessage

from rag.chain import answer_question


def main() -> None:
    print("HR assistant ready. Type 'exit' to quit.\n")
    chat_history = []

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        try:
            response = answer_question(question, chat_history)
        except Exception as exc:
            print(f"Error: {exc}")
            continue

        print(f"\nAssistant: {response.answer}\n")
        if response.sources:
            names = {doc.metadata.get("source", "unknown") for doc in response.sources}
            print(f"Sources: {', '.join(sorted(names))}\n")

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=response.answer))


if __name__ == "__main__":
    main()
