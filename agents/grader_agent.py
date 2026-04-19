"""
agents/grader_agent.py

Scores each retrieved document for relevance to the query.
Documents below the threshold are filtered out before generation.

If too few documents survive grading, the pipeline re-routes to the
fallback source (vector_db → web_search, or vice versa).
"""

from typing import List
from core.llm import LLM
from core.document import Document

SYSTEM_PROMPT = """You are a retrieval grading agent.

Given a user query and a retrieved document, assess whether the document
contains information relevant to answering the query.

Respond ONLY with a valid JSON object:
{
  "score": 0.0-1.0,
  "reason": "<one sentence>"
}

Score guide:
  1.0  — document directly answers the query
  0.7  — document is relevant but incomplete
  0.4  — tangentially related
  0.0  — unrelated or noise
"""


class GraderAgent:
    """
    Filters retrieved documents by relevance score.

    Args:
        llm: LLM instance used for grading
        threshold: minimum relevance score to keep a document (default 0.5)
    """

    def __init__(self, llm: LLM, threshold: float = 0.5):
        self.llm = llm
        self.threshold = threshold

    def grade(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Score each document and return only those above threshold.
        Mutates document.relevance_score in place.
        """
        graded = []
        for doc in documents:
            result = self.llm.json_chat(
                system_prompt=SYSTEM_PROMPT,
                user_message=(
                    f"Query: {query}\n\n"
                    f"Document:\n{doc.content[:1000]}"  # truncate to save tokens
                ),
            )
            score = float(result.get("score", 0.0))
            doc.relevance_score = score
            doc.metadata["grade_reason"] = result.get("reason", "")

            if score >= self.threshold:
                graded.append(doc)

        # Sort best documents first
        graded.sort(key=lambda d: d.relevance_score, reverse=True)
        return graded
