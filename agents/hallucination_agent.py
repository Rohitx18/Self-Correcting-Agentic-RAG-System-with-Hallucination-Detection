"""
agents/hallucination_agent.py

Checks whether the generated answer is grounded in the retrieved documents.
If not, it flags the answer as hallucinated so the pipeline can retry.

This is the self-correction loop that separates agentic RAG from naive RAG.
"""

from typing import List
from core.llm import LLM
from core.document import Document

SYSTEM_PROMPT = """You are a hallucination detection agent.

Given a user query, a set of source documents, and a generated answer,
determine whether the answer is factually grounded in the documents.

Respond ONLY with a valid JSON object:
{
  "grounded": true | false,
  "confidence": 0.0-1.0,
  "issues": ["<list of specific unsupported claims, or empty list>"]
}

Rules:
- Mark grounded=false if the answer contains facts NOT found in the documents
- Mark grounded=false if the answer contradicts the documents
- Grounded=true is acceptable even if the answer is incomplete (partial is OK)
- Confidence reflects how certain you are of your verdict
"""


class HallucinationAgent:
    """
    Verifies that the generated answer is grounded in retrieved documents.

    Args:
        llm: LLM instance used for checking
        confidence_threshold: minimum confidence to trust the check (default 0.7)
    """

    def __init__(self, llm: LLM, confidence_threshold: float = 0.7):
        self.llm = llm
        self.confidence_threshold = confidence_threshold

    def check(
        self,
        query: str,
        answer: str,
        documents: List[Document],
    ) -> dict:
        """
        Returns:
            {
                "grounded": bool,
                "confidence": float,
                "issues": List[str]
            }
        """
        context = "\n\n---\n\n".join(
            f"[Source {i+1} ({doc.source})]\n{doc.content[:800]}"
            for i, doc in enumerate(documents)
        )

        result = self.llm.json_chat(
            system_prompt=SYSTEM_PROMPT,
            user_message=(
                f"Query: {query}\n\n"
                f"Source documents:\n{context}\n\n"
                f"Generated answer:\n{answer}"
            ),
        )

        # If confidence is too low, treat as inconclusive (assume grounded)
        confidence = float(result.get("confidence", 1.0))
        if confidence < self.confidence_threshold:
            result["grounded"] = True
            result["issues"] = []

        return result
