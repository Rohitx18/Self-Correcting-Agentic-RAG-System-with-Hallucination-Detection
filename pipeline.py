"""
pipeline.py — Agentic RAG Orchestrator

Wires all agents and tools together into a self-correcting pipeline:

  Query
    → RouterAgent          (decide: vector_db | web_search | hybrid)
    → Retrieval tools      (fetch raw documents)
    → GraderAgent          (filter irrelevant docs; re-route if too few pass)
    → LLM generation       (answer from graded context)
    → HallucinationAgent   (verify answer is grounded; retry if not)
    → Final answer

The pipeline logs every decision so you can audit the agent reasoning.
"""

from typing import Optional
from dataclasses import dataclass, field

from core.llm import LLM
from core.document import Document
from agents.router_agent import RouterAgent
from agents.grader_agent import GraderAgent
from agents.hallucination_agent import HallucinationAgent
from tools.vector_retriever import VectorRetriever
from tools.web_search_tool import WebSearchTool

GENERATION_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question using ONLY the provided context documents.
If the context does not contain enough information, say so honestly.
Do not invent facts. Cite the source type (vector_db / web_search) when relevant.
"""

MAX_RETRIES = 2


@dataclass
class PipelineResult:
    query: str
    answer: str
    route: str
    documents_retrieved: int
    documents_after_grading: int
    hallucination_check: dict
    retries: int
    agent_log: list = field(default_factory=list)

    def __str__(self) -> str:
        sep = "─" * 60
        lines = [
            sep,
            f"Query:       {self.query}",
            f"Route:       {self.route}",
            f"Docs:        {self.documents_retrieved} retrieved → {self.documents_after_grading} graded",
            f"Retries:     {self.retries}",
            f"Grounded:    {self.hallucination_check.get('grounded', '?')} "
            f"(confidence {self.hallucination_check.get('confidence', 0):.2f})",
            sep,
            "Answer:",
            self.answer,
            sep,
        ]
        if self.hallucination_check.get("issues"):
            lines.append("⚠ Flagged issues: " + "; ".join(self.hallucination_check["issues"]))
        return "\n".join(lines)


class AgenticRAGPipeline:
    """
    Self-correcting RAG pipeline with autonomous routing and grading.

    Args:
        llm:            LLM instance for all agent and generation calls
        retriever:      VectorRetriever (local FAISS-based)
        web_search:     WebSearchTool (Tavily fallback)
        grade_threshold: min relevance score to keep a document
        min_docs:       if fewer than this many docs pass grading, trigger fallback
    """

    def __init__(
        self,
        llm: LLM,
        retriever: Optional[VectorRetriever] = None,
        web_search: Optional[WebSearchTool] = None,
        grade_threshold: float = 0.5,
        min_docs: int = 1,
    ):
        self.llm = llm
        self.retriever = retriever or VectorRetriever()
        self.web_search = web_search or WebSearchTool()

        self.router = RouterAgent(llm)
        self.grader = GraderAgent(llm, threshold=grade_threshold)
        self.hallucination_checker = HallucinationAgent(llm)

        self.min_docs = min_docs

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, query: str) -> PipelineResult:
        log = []

        # Step 1 — Route
        routing = self.router.route(query)
        route = routing["route"]
        log.append(f"[Router] route={route!r}  reason={routing['reason']!r}")
        print(f"[1/4] Router → {route}  ({routing['reason']})")

        # Step 2 — Retrieve
        raw_docs = self._retrieve(query, route)
        log.append(f"[Retrieval] fetched {len(raw_docs)} documents via {route!r}")
        print(f"[2/4] Retrieved {len(raw_docs)} documents")

        # Step 3 — Grade; fall back if too few pass
        graded_docs = self.grader.grade(query, raw_docs)
        log.append(f"[Grader] {len(graded_docs)}/{len(raw_docs)} documents passed threshold")
        print(f"[3/4] Grader → {len(graded_docs)} relevant documents")

        if len(graded_docs) < self.min_docs:
            fallback_route = "web_search" if route == "vector_db" else "vector_db"
            log.append(f"[Grader] too few docs — fallback to {fallback_route!r}")
            print(f"       ↳ too few docs, falling back to {fallback_route!r}")
            fallback_docs = self._retrieve(query, fallback_route)
            graded_docs = self.grader.grade(query, raw_docs + fallback_docs)

        # Step 4 — Generate with self-correction loop
        answer, hallucination_result, retries = self._generate_with_retry(query, graded_docs, log)
        print(f"[4/4] Generated answer (retries={retries}, grounded={hallucination_result.get('grounded')})")

        return PipelineResult(
            query=query,
            answer=answer,
            route=route,
            documents_retrieved=len(raw_docs),
            documents_after_grading=len(graded_docs),
            hallucination_check=hallucination_result,
            retries=retries,
            agent_log=log,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retrieve(self, query: str, route: str) -> list:
        if route == "vector_db":
            return self.retriever.retrieve(query)
        elif route == "web_search":
            return self.web_search.retrieve(query)
        else:  # hybrid
            vec_docs = self.retriever.retrieve(query)
            web_docs = self.web_search.retrieve(query)
            return vec_docs + web_docs

    def _build_context(self, documents: list) -> str:
        parts = []
        for i, doc in enumerate(documents, 1):
            header = f"[Doc {i} | source={doc.source} | relevance={doc.relevance_score:.2f}]"
            if doc.url:
                header += f" | url={doc.url}"
            parts.append(f"{header}\n{doc.content}")
        return "\n\n".join(parts)

    def _generate_with_retry(
        self, query: str, documents: list, log: list
    ) -> tuple[str, dict, int]:
        """Generate and optionally retry if the hallucination checker fails."""
        context = self._build_context(documents)
        retries = 0
        hallucination_result = {}

        for attempt in range(MAX_RETRIES + 1):
            answer = self.llm.chat(
                system_prompt=GENERATION_SYSTEM_PROMPT,
                user_message=f"Context:\n{context}\n\nQuestion: {query}",
            )

            hallucination_result = self.hallucination_checker.check(query, answer, documents)
            grounded = hallucination_result.get("grounded", True)
            log.append(
                f"[HallucinationChecker] attempt={attempt+1}  grounded={grounded}  "
                f"issues={hallucination_result.get('issues', [])}"
            )

            if grounded:
                break

            retries += 1
            if attempt < MAX_RETRIES:
                issues = "; ".join(hallucination_result.get("issues", []))
                print(f"       ↳ Hallucination detected ({issues}) — retrying generation")
                # Inject feedback into next generation
                context = (
                    f"IMPORTANT: A previous answer was flagged for these issues: {issues}\n"
                    f"Please correct these in your new answer.\n\n" + context
                )

        return answer, hallucination_result, retries
