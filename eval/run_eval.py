"""
eval/run_eval.py — run the full evaluation suite and print a report.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --output eval/results.csv
    python eval/run_eval.py --provider anthropic
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.llm import LLM
from tools.vector_retriever import VectorRetriever
from tools.web_search_tool import WebSearchTool
from pipeline import AgenticRAGPipeline
from eval.evaluator import Evaluator
from eval.eval_dataset import EVAL_SAMPLES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",   type=str, default=None, help="Save CSV to this path")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic"])
    parser.add_argument("--n",        type=int, default=None, help="Only run first N samples")
    args = parser.parse_args()

    llm = LLM(provider=args.provider, temperature=0.0)
    retriever = VectorRetriever()
    web_search = WebSearchTool()
    pipeline = AgenticRAGPipeline(llm=llm, retriever=retriever, web_search=web_search)

    # Use a separate, possibly stronger LLM as judge
    judge_llm = LLM(provider=args.provider, temperature=0.0)
    evaluator = Evaluator(pipeline=pipeline, judge_llm=judge_llm)

    samples = EVAL_SAMPLES[: args.n] if args.n else EVAL_SAMPLES
    report = evaluator.evaluate(samples)
    report.print_summary()

    if args.output:
        report.to_csv(args.output)


if __name__ == "__main__":
    main()
