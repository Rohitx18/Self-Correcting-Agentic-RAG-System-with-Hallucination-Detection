"""
tests/test_agents.py

Unit tests for RouterAgent, GraderAgent, and HallucinationAgent.
All LLM calls are mocked so tests run instantly without API keys.

Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch

from core.document import Document
from agents.router_agent import RouterAgent
from agents.grader_agent import GraderAgent
from agents.hallucination_agent import HallucinationAgent


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

def make_llm(json_return: dict):
    """Return a mock LLM whose json_chat always returns json_return."""
    llm = MagicMock()
    llm.json_chat.return_value = json_return
    return llm


def make_doc(content: str, source: str = "vector_db") -> Document:
    return Document(content=content, source=source)


# ─────────────────────────────────────────────
# RouterAgent
# ─────────────────────────────────────────────

class TestRouterAgent:

    def test_routes_to_vector_db(self):
        llm = make_llm({"route": "vector_db", "reason": "established concept"})
        agent = RouterAgent(llm)
        result = agent.route("What is backpropagation?")
        assert result["route"] == "vector_db"
        assert "reason" in result

    def test_routes_to_web_search(self):
        llm = make_llm({"route": "web_search", "reason": "needs current info"})
        agent = RouterAgent(llm)
        result = agent.route("What is the latest GPT-4 benchmark?")
        assert result["route"] == "web_search"

    def test_routes_hybrid(self):
        llm = make_llm({"route": "hybrid", "reason": "needs both"})
        agent = RouterAgent(llm)
        result = agent.route("Compare BERT with recent LLMs")
        assert result["route"] == "hybrid"

    def test_invalid_route_falls_back(self):
        llm = make_llm({"route": "invalid_value", "reason": "bad"})
        agent = RouterAgent(llm)
        result = agent.route("Something ambiguous")
        assert result["route"] == "vector_db"  # safe fallback

    def test_llm_called_with_query(self):
        llm = make_llm({"route": "vector_db", "reason": "test"})
        agent = RouterAgent(llm)
        agent.route("What is dropout?")
        call_args = llm.json_chat.call_args
        assert "What is dropout?" in call_args.kwargs.get("user_message", "")


# ─────────────────────────────────────────────
# GraderAgent
# ─────────────────────────────────────────────

class TestGraderAgent:

    def test_keeps_high_score_docs(self):
        llm = make_llm({"score": 0.9, "reason": "directly relevant"})
        agent = GraderAgent(llm, threshold=0.5)
        docs = [make_doc("Dropout regularises neural networks by randomly zeroing activations.")]
        result = agent.grade("What is dropout?", docs)
        assert len(result) == 1
        assert result[0].relevance_score == pytest.approx(0.9)

    def test_filters_low_score_docs(self):
        llm = make_llm({"score": 0.2, "reason": "unrelated"})
        agent = GraderAgent(llm, threshold=0.5)
        docs = [make_doc("The Eiffel Tower was built in 1889.")]
        result = agent.grade("What is dropout?", docs)
        assert len(result) == 0

    def test_sorts_by_score_descending(self):
        scores = [0.4, 0.9, 0.6]
        call_count = 0

        def fake_json_chat(**kwargs):
            nonlocal call_count
            result = {"score": scores[call_count], "reason": "test"}
            call_count += 1
            return result

        llm = MagicMock()
        llm.json_chat.side_effect = fake_json_chat
        agent = GraderAgent(llm, threshold=0.3)
        docs = [make_doc(f"doc {i}") for i in range(3)]
        result = agent.grade("query", docs)
        assert result[0].relevance_score >= result[-1].relevance_score

    def test_grade_reason_stored_in_metadata(self):
        llm = make_llm({"score": 0.8, "reason": "closely matches"})
        agent = GraderAgent(llm, threshold=0.5)
        docs = [make_doc("Transformers use self-attention.")]
        result = agent.grade("attention mechanism", docs)
        assert result[0].metadata.get("grade_reason") == "closely matches"

    def test_empty_document_list(self):
        llm = make_llm({"score": 0.9, "reason": "n/a"})
        agent = GraderAgent(llm, threshold=0.5)
        result = agent.grade("query", [])
        assert result == []
        llm.json_chat.assert_not_called()


# ─────────────────────────────────────────────
# HallucinationAgent
# ─────────────────────────────────────────────

class TestHallucinationAgent:

    def test_grounded_answer_passes(self):
        llm = make_llm({"grounded": True, "confidence": 0.95, "issues": []})
        agent = HallucinationAgent(llm, confidence_threshold=0.7)
        docs = [make_doc("Transformers use self-attention layers.")]
        result = agent.check("How do transformers work?", "Transformers use self-attention.", docs)
        assert result["grounded"] is True
        assert result["issues"] == []

    def test_hallucinated_answer_flagged(self):
        llm = make_llm({
            "grounded": False,
            "confidence": 0.9,
            "issues": ["claims BERT was released in 2022 — docs say 2018"]
        })
        agent = HallucinationAgent(llm, confidence_threshold=0.7)
        docs = [make_doc("BERT was released by Google in 2018.")]
        result = agent.check("When was BERT released?", "BERT was released in 2022.", docs)
        assert result["grounded"] is False
        assert len(result["issues"]) > 0

    def test_low_confidence_treated_as_grounded(self):
        """When the checker itself is uncertain, assume grounded to avoid false positives."""
        llm = make_llm({"grounded": False, "confidence": 0.4, "issues": ["maybe wrong"]})
        agent = HallucinationAgent(llm, confidence_threshold=0.7)
        docs = [make_doc("Some content.")]
        result = agent.check("q", "a", docs)
        assert result["grounded"] is True
        assert result["issues"] == []

    def test_multiple_docs_included_in_prompt(self):
        llm = make_llm({"grounded": True, "confidence": 0.9, "issues": []})
        agent = HallucinationAgent(llm)
        docs = [make_doc(f"Fact {i}.") for i in range(3)]
        agent.check("question", "answer", docs)
        call_args = llm.json_chat.call_args
        user_msg = call_args.kwargs.get("user_message", "")
        assert "Fact 0" in user_msg
        assert "Fact 2" in user_msg
