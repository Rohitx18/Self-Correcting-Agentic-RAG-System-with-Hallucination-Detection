from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    """A retrieved document with content and metadata."""
    content: str
    source: str                        # "vector_db" | "web_search"
    url: Optional[str] = None
    relevance_score: float = 0.0       # set by GraderAgent
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(source={self.source!r}, score={self.relevance_score:.2f}, content={preview!r}...)"
