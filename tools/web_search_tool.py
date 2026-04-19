"""
tools/web_search_tool.py

Web search fallback using the Tavily Search API.
Tavily is purpose-built for RAG: it returns clean, summarised snippets
rather than raw HTML, which reduces the need for a separate scraping step.

Swap guide:
  - Replace with SerpAPI:  pip install google-search-results
  - Replace with DuckDuckGo (free, no key): pip install duckduckgo-search
        from duckduckgo_search import DDGS
        results = list(DDGS().text(query, max_results=top_k))

API key: set TAVILY_API_KEY environment variable
Sign up free at https://tavily.com
"""

import os
from typing import List

from core.document import Document


class WebSearchTool:
    """
    Retrieves up-to-date documents via Tavily web search.

    Args:
        top_k: number of search results to return
    """

    def __init__(self, top_k: int = 4):
        self.top_k = top_k
        self._api_key = os.environ.get("TAVILY_API_KEY", "")

    def retrieve(self, query: str) -> List[Document]:
        """Search the web and return results as Document objects."""
        if not self._api_key:
            print("[WebSearchTool] TAVILY_API_KEY not set — skipping web search.")
            return []

        from tavily import TavilyClient
        client = TavilyClient(api_key=self._api_key)

        response = client.search(
            query=query,
            max_results=self.top_k,
            include_answer=False,
            search_depth="advanced",
        )

        documents = []
        for result in response.get("results", []):
            documents.append(
                Document(
                    content=result.get("content", ""),
                    source="web_search",
                    url=result.get("url"),
                    metadata={
                        "title": result.get("title", ""),
                        "score": result.get("score", 0.0),
                    },
                )
            )
        return documents
