"""
tests/test_pipeline.py

Integration tests for AgenticRAGPipeline.
All external calls (LLM, retriever, web search) are mocked.

Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch

from core.document import Document
from pipeline import AgenticRAGPipeline


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def make_doc(content: str, source: str = "vector_db", score: float = 0.8) -> Document:
    d = Document(content=content, source=source)
    d.relevance_score = score
    return d


def build_pipeline(
    route="vector_db",
    route_reason="test route",
    grade_score=0.9,
    grounded=True,
    halluc_issues=None,
    vec_docs=None,
    web_docs=None,
    llm_answer="This is the generated answer.",
):
    """Build a fully mocked pipeline."""

    llm = MagicMock()

    # json_chat is called by RouterAgent, GraderAgent, HallucinationAgent
    json_responses = [
        {"route": route, "reason": route_reason},             # RouterAgent
        {"score": grade_score, "reason": "relevant"},         # GraderAgent per doc
        {"score": grade_score, "reason": "relevant"},
        {"grounded": grounded, "confidence": 0.95, "issues": halluc_issues or []},
    ]
    llm.json_chat.side_effect = json_responses

    # chat() is called by the generator
    llm.chat.return_value = llm_answer

    retriever = MagicMock()
    retriever.retrieve.return_value = vec_docs or [
        make_doc("Transformers use self-attention."),
        make_doc("Attention is all you need."),
    ]

    web = MagicMock()
    web.retrieve.return_value = web_docs or []

    return AgenticRAGPipeline(llm=llm, retriever=retriever, web_search=web)


# ─────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────

class TestPipelineRouting:

    def test_vector_db_route_calls_retriever(self):
        pipeline = build_pipeline(route="vector_db")
        pipeline.run("How does attention work?")
        pipeline.retriever.retrieve.assert_called_once()
        pipeline.web_search.retrieve.assert_not_called()

    def test_web_search_route_calls_web(self):
        pipeline = build_pipeline(route="web_search")
        pipeline.run("Latest GPT-4 updates?")
        pipeline.web_search.retrieve.assert_called_once()
        pipeline.retriever.retrieve.assert_not_called()

    def test_hybrid_route_calls_both(self):
        # Extra json_chat responses for both retriever doc gradings
        pipeline = build_pipeline(route="hybrid")
        pipeline.llm.json_chat.side_effect = [
            {"route": "hybrid", "reason": "needs both"},
            {"score": 0.9, "reason": "relevant"},
            {"score": 0.8, "reason": "relevant"},
            {"grounded": True, "confidence": 0.9, "issues": []},
        ]
        pipeline.run("Compare BERT with recent models")
        pipeline.retriever.retrieve.assert_called_once()
        pipeline.web_search.retrieve.assert_called_once()


class TestPipelineGrading:

    def test_low_grade_triggers_fallback(self):
        """When all docs fail grading, the pipeline should call the fallback source."""
        pipeline = build_pipeline(route="vector_db", grade_score=0.1)
        # All grade calls return 0.1 (below threshold), so fallback to web_search
        pipeline.llm.json_chat.side_effect = [
            {"route": "vector_db", "reason": "concept"},
            {"score": 0.1, "reason": "unrelated"},   # grade vec doc 1
            {"score": 0.1, "reason": "unrelated"},   # grade vec doc 2
            {"score": 0.85, "reason": "relevant"},   # grade web doc 1 (after fallback)
            {"grounded": True, "confidence": 0.9, "issues": []},
        ]
        pipeline.web_search.retrieve.return_value = [
            make_doc("Relevant web result", source="web_search")
        ]
        result = pipeline.run("obscure query")
        # Web search must have been called as fallback
        pipeline.web_search.retrieve.assert_called()

    def test_result_counts_correct(self):
        pipeline = build_pipeline(route="vector_db", grade_score=0.9)
        result = pipeline.run("How does attention work?")
        assert result.documents_retrieved == 2
        assert result.documents_after_grading == 2


class TestPipelineHallucination:

    def test_grounded_answer_no_retry(self):
        pipeline = build_pipeline(grounded=True)
        result = pipeline.run("What is dropout?")
        assert result.retries == 0
        assert result.hallucination_check["grounded"] is True

    def test_hallucinated_answer_triggers_retry(self):
        pipeline = build_pipeline()
        pipeline.llm.json_chat.side_effect = [
            {"route": "vector_db", "reason": "concept"},
            {"score": 0.9, "reason": "relevant"},
            {"score": 0.9, "reason": "relevant"},
            {"grounded": False, "confidence": 0.9, "issues": ["invented date"]},   # 1st check
            {"grounded": True,  "confidence": 0.95, "issues": []},                 # 2nd check
        ]
        pipeline.llm.chat.return_value = "Corrected answer."
        result = pipeline.run("When was BERT released?")
        assert result.retries == 1

    def test_max_retries_respected(self):
        pipeline = build_pipeline()
        # All hallucination checks fail
        pipeline.llm.json_chat.side_effect = [
            {"route": "vector_db", "reason": "concept"},
            {"score": 0.9, "reason": "relevant"},
            {"score": 0.9, "reason": "relevant"},
            {"grounded": False, "confidence": 0.9, "issues": ["issue"]},
            {"grounded": False, "confidence": 0.9, "issues": ["issue"]},
            {"grounded": False, "confidence": 0.9, "issues": ["issue"]},
        ]
        result = pipeline.run("question")
        # Should not exceed MAX_RETRIES (2) attempts
        assert result.retries <= 2


class TestPipelineResult:

    def test_result_contains_all_fields(self):
        pipeline = build_pipeline()
        result = pipeline.run("What is backpropagation?")
        assert result.query == "What is backpropagation?"
        assert result.answer
        assert result.route in ("vector_db", "web_search", "hybrid")
        assert isinstance(result.documents_retrieved, int)
        assert isinstance(result.documents_after_grading, int)
        assert isinstance(result.agent_log, list)
        assert len(result.agent_log) > 0

    def test_result_str_includes_key_info(self):
        pipeline = build_pipeline(llm_answer="Self-attention computes weighted sums.")
        result = pipeline.run("How does attention work?")
        text = str(result)
        assert "How does attention work?" in text
        assert "Self-attention computes weighted sums." in text
