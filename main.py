"""
main.py — CLI entry point for the Agentic RAG pipeline.

Usage:
    python main.py --ingest                         # build the vector index
    python main.py --query "What is backpropagation?"
    python main.py --query "..." --provider anthropic
    python main.py --demo                           # run 3 sample queries
"""

import argparse
import sys
from pathlib import Path

from core.llm import LLM
from tools.vector_retriever import VectorRetriever
from tools.web_search_tool import WebSearchTool
from pipeline import AgenticRAGPipeline

SAMPLE_DOCS_PATH = "data/sample_docs.txt"

DEMO_QUERIES = [
    "What are the key differences between LSTM and Transformer architectures?",
    "How does the attention mechanism work in transformers?",
    "What are best practices for preventing overfitting in deep learning?",
]


def build_pipeline(provider: str = "openai") -> AgenticRAGPipeline:
    llm = LLM(provider=provider, temperature=0.0)
    retriever = VectorRetriever(top_k=4)
    web_search = WebSearchTool(top_k=4)
    return AgenticRAGPipeline(llm=llm, retriever=retriever, web_search=web_search)


def ingest_docs(retriever: VectorRetriever) -> None:
    """Read sample_docs.txt and ingest into FAISS."""
    path = Path(SAMPLE_DOCS_PATH)
    if not path.exists():
        print(f"[ingest] Sample docs not found at {SAMPLE_DOCS_PATH}")
        sys.exit(1)

    raw = path.read_text(encoding="utf-8")
    # Split on double newline — each paragraph is one document chunk
    chunks = [c.strip() for c in raw.split("\n\n") if len(c.strip()) > 40]
    print(f"[ingest] Ingesting {len(chunks)} document chunks...")
    retriever.ingest(chunks)
    print("[ingest] Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Pipeline")
    parser.add_argument("--ingest",   action="store_true", help="Ingest sample_docs.txt into FAISS")
    parser.add_argument("--query",    type=str, default=None, help="Question to answer")
    parser.add_argument("--demo",     action="store_true", help="Run demo queries")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic"])
    args = parser.parse_args()

    if args.ingest:
        llm = LLM(provider=args.provider)
        retriever = VectorRetriever()
        ingest_docs(retriever)
        return

    pipeline = build_pipeline(provider=args.provider)

    if args.demo:
        for query in DEMO_QUERIES:
            result = pipeline.run(query)
            print(result)
            print()
        return

    if args.query:
        result = pipeline.run(args.query)
        print(result)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
