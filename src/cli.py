"""
Simple command-line interface for the FDA Drug Label RAG Assistant.
Useful for quick testing without spinning up Streamlit.

Usage:
    export GROQ_API_KEY=gsk_...
    python src/cli.py "Can I take metformin with furosemide?"
"""
import sys

from retrieve import Retriever
from generate import answer_question


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/cli.py "your question here"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    retriever = Retriever()

    print(f"Query: {query}\n")
    result = answer_question(query, retriever)

    print("=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])

    if result["sources"]:
        print("\n" + "=" * 60)
        print("SOURCES (retrieved label sections)")
        print("=" * 60)
        for s in result["sources"]:
            print(f"- {s['drug']} :: {s['section']}  (relevance {s['score']:.2f})")
            if s["url"]:
                print(f"    {s['url']}")


if __name__ == "__main__":
    main()
