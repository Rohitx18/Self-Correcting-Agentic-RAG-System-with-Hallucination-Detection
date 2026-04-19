"""
agents/router_agent.py

Classifies an incoming query into one of three routing strategies:
  - "vector_db"    → answer lives in the local knowledge base
  - "web_search"   → requires up-to-date or external information
  - "hybrid"       → use both, merge results

The agent uses an LLM call with structured JSON output so the decision
is explainable and easy to log.
"""

from core.llm import LLM

SYSTEM_PROMPT = """You are a query routing agent for a RAG system.

Given a user question, decide where to retrieve information from.

Respond ONLY with a valid JSON object — no explanation, no markdown fences.
Schema:
{
  "route": "vector_db" | "web_search" | "hybrid",
  "reason": "<one sentence rationale>"
}

Routing rules:
- "vector_db"  → question about established concepts, internal docs, or domain knowledge
- "web_search" → question needs recent news, live data, current events, or URLs
- "hybrid"     → question benefits from both (e.g. compare a well-known concept with recent updates)
"""


class RouterAgent:
    """Decides which retrieval path to follow for a given query."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def route(self, query: str) -> dict:
        """
        Returns:
            {
                "route": "vector_db" | "web_search" | "hybrid",
                "reason": str
            }
        """
        result = self.llm.json_chat(
            system_prompt=SYSTEM_PROMPT,
            user_message=f"Query: {query}",
        )

        route = result.get("route", "vector_db")
        if route not in ("vector_db", "web_search", "hybrid"):
            route = "vector_db"  # safe fallback

        return {"route": route, "reason": result.get("reason", "")}
