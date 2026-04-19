"""
eval/evaluator.py

RAG Evaluation Framework — measures pipeline quality across a labelled dataset.

Metrics computed:
  - answer_relevance   : does the answer address the query?
  - faithfulness       : is the answer grounded in retrieved docs (no hallucinations)?
  - context_recall     : did retrieval fetch the necessary information?
  - routing_accuracy   : did the router pick the right source?
  - avg_grade_score    : average document relevance score after grading
  - retry_rate         : fraction of queries that triggered a retry
  - latency_ms         : average end-to-end latency per query

These map directly to the RAGAS framework's metrics (Retrieval Augmented Generation Assessment).
Implementing them from scratch demonstrates deeper understanding than using RAGAS as a black box.

Usage:
    from eval.evaluator import Evaluator, EvalSample
    from pipeline import AgenticRAGPipeline

    samples = [
        EvalSample(
            query="What is dropout?",
            expected_answer="Dropout randomly zeroes activations during training.",
            expected_route="vector_db",
        ),
        ...
    ]

    evaluator = Evaluator(pipeline, llm)
    report = evaluator.evaluate(samples)
    report.print_summary()
    report.to_csv("eval/results.csv")
"""

import time
import csv
from dataclasses import dataclass, field
from typing import List, Optional

from core.llm import LLM
from pipeline import AgenticRAGPipeline, PipelineResult


# ─────────────────────────────────────────────
# Data types
# ─────────────────────────────────────────────

@dataclass
class EvalSample:
    """A single labelled evaluation example."""
    query: str
    expected_answer: str                        # ground-truth answer
    expected_route: Optional[str] = None        # "vector_db" | "web_search" | None
    id: str = ""


@dataclass
class EvalRecord:
    """Result of evaluating one query."""
    sample_id: str
    query: str
    answer: str
    expected_answer: str
    route: str
    expected_route: Optional[str]
    answer_relevance: float      # 0–1
    faithfulness: float          # 0–1
    context_recall: float        # 0–1
    routing_correct: bool
    avg_grade_score: float
    retried: bool
    latency_ms: float
    raw_result: PipelineResult = field(repr=False)


# ─────────────────────────────────────────────
# Scoring prompts
# ─────────────────────────────────────────────

RELEVANCE_PROMPT = """You are an evaluation judge.

Given a query and an answer, score how well the answer addresses the query.

Respond ONLY with JSON:
{"score": 0.0-1.0, "reason": "<one sentence>"}

1.0 = complete, accurate answer
0.5 = partially addresses the query
0.0 = unrelated or missing answer
"""

FAITHFULNESS_PROMPT = """You are an evaluation judge.

Given retrieved context documents and a generated answer, score whether the
answer is fully grounded in the documents (no hallucinated facts).

Respond ONLY with JSON:
{"score": 0.0-1.0, "reason": "<one sentence>"}

1.0 = every claim is supported by the documents
0.5 = mostly grounded with minor unsupported claims
0.0 = major fabricated claims not in the documents
"""

CONTEXT_RECALL_PROMPT = """You are an evaluation judge.

Given the expected answer and the retrieved context, score whether the
context contains the information needed to produce the expected answer.

Respond ONLY with JSON:
{"score": 0.0-1.0, "reason": "<one sentence>"}

1.0 = context fully supports the expected answer
0.5 = context partially covers the expected answer
0.0 = context missing all necessary information
"""


# ─────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────

class Evaluator:
    """
    Runs the pipeline on labelled samples and computes RAG quality metrics.

    Args:
        pipeline: the AgenticRAGPipeline to evaluate
        judge_llm: LLM used as a judge for scoring (can be different from pipeline LLM)
    """

    def __init__(self, pipeline: AgenticRAGPipeline, judge_llm: LLM):
        self.pipeline = pipeline
        self.llm = judge_llm

    def evaluate(self, samples: List[EvalSample]) -> "EvalReport":
        records = []
        for i, sample in enumerate(samples):
            print(f"[Eval {i+1}/{len(samples)}] {sample.query[:60]}...")
            record = self._eval_single(sample)
            records.append(record)
        return EvalReport(records)

    def _eval_single(self, sample: EvalSample) -> EvalRecord:
        start = time.perf_counter()
        result = self.pipeline.run(sample.query)
        latency_ms = (time.perf_counter() - start) * 1000

        context = "\n\n".join(
            d.content[:600] for d in getattr(result, "_graded_docs", [])
        ) or "(no context)"

        answer_relevance = self._score(
            RELEVANCE_PROMPT,
            f"Query: {sample.query}\nAnswer: {result.answer}",
        )
        faithfulness = self._score(
            FAITHFULNESS_PROMPT,
            f"Context:\n{context}\n\nAnswer:\n{result.answer}",
        )
        context_recall = self._score(
            CONTEXT_RECALL_PROMPT,
            f"Expected answer: {sample.expected_answer}\n\nContext:\n{context}",
        )

        routing_correct = (
            sample.expected_route is None
            or result.route == sample.expected_route
        )

        avg_grade = result.documents_after_grading / max(result.documents_retrieved, 1)

        return EvalRecord(
            sample_id=sample.id or str(hash(sample.query))[:8],
            query=sample.query,
            answer=result.answer,
            expected_answer=sample.expected_answer,
            route=result.route,
            expected_route=sample.expected_route,
            answer_relevance=answer_relevance,
            faithfulness=faithfulness,
            context_recall=context_recall,
            routing_correct=routing_correct,
            avg_grade_score=avg_grade,
            retried=result.retries > 0,
            latency_ms=latency_ms,
            raw_result=result,
        )

    def _score(self, system_prompt: str, user_message: str) -> float:
        result = self.llm.json_chat(system_prompt=system_prompt, user_message=user_message)
        return min(1.0, max(0.0, float(result.get("score", 0.0))))


# ─────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────

class EvalReport:
    def __init__(self, records: List[EvalRecord]):
        self.records = records

    def _avg(self, attr: str) -> float:
        values = [getattr(r, attr) for r in self.records]
        return sum(values) / len(values) if values else 0.0

    @property
    def answer_relevance(self) -> float:
        return self._avg("answer_relevance")

    @property
    def faithfulness(self) -> float:
        return self._avg("faithfulness")

    @property
    def context_recall(self) -> float:
        return self._avg("context_recall")

    @property
    def routing_accuracy(self) -> float:
        return sum(1 for r in self.records if r.routing_correct) / max(len(self.records), 1)

    @property
    def retry_rate(self) -> float:
        return sum(1 for r in self.records if r.retried) / max(len(self.records), 1)

    @property
    def avg_latency_ms(self) -> float:
        return self._avg("latency_ms")

    def print_summary(self) -> None:
        sep = "═" * 50
        print(sep)
        print("  AGENTIC RAG — EVALUATION REPORT")
        print(sep)
        print(f"  Samples evaluated:  {len(self.records)}")
        print(f"  Answer relevance:   {self.answer_relevance:.3f}")
        print(f"  Faithfulness:       {self.faithfulness:.3f}")
        print(f"  Context recall:     {self.context_recall:.3f}")
        print(f"  Routing accuracy:   {self.routing_accuracy:.3f}")
        print(f"  Retry rate:         {self.retry_rate:.3f}")
        print(f"  Avg latency (ms):   {self.avg_latency_ms:.1f}")
        print(sep)
        failures = [r for r in self.records if r.faithfulness < 0.5]
        if failures:
            print(f"\n  ⚠  Low-faithfulness queries ({len(failures)}):")
            for r in failures:
                print(f"     [{r.sample_id}] {r.query[:60]}... (faithfulness={r.faithfulness:.2f})")

    def to_csv(self, path: str) -> None:
        fieldnames = [
            "sample_id", "query", "route", "expected_route",
            "answer_relevance", "faithfulness", "context_recall",
            "routing_correct", "avg_grade_score", "retried", "latency_ms",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.records:
                writer.writerow({k: getattr(r, k) for k in fieldnames})
        print(f"[Eval] Results saved to {path}")
