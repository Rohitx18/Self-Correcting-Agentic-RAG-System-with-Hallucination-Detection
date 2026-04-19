"""
tools/vector_retriever.py

Dense retrieval using FAISS + OpenAI text-embedding-3-small.

Responsibilities:
  - Ingest documents: embed and store in a local FAISS index
  - Retrieve: embed the query, find top-k nearest neighbours
  - Persist: save/load the index to disk so ingestion is a one-time step

Swap guide:
  - Replace OpenAI embeddings with sentence-transformers for fully local inference:
      from sentence_transformers import SentenceTransformer
      model = SentenceTransformer("BAAI/bge-small-en-v1.5")
      embeddings = model.encode(texts)
  - Replace FAISS with ChromaDB by implementing the same ingest/retrieve interface
"""

import os
import pickle
from typing import List

import numpy as np

from core.document import Document

DEFAULT_INDEX_PATH = "data/faiss_index.pkl"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536


class VectorRetriever:
    """
    Local FAISS vector store with OpenAI embeddings.

    Args:
        index_path: where to save/load the FAISS index
        top_k: number of documents to return per query
    """

    def __init__(self, index_path: str = DEFAULT_INDEX_PATH, top_k: int = 4):
        import faiss
        self.top_k = top_k
        self.index_path = index_path
        self._documents: List[str] = []
        self._index = faiss.IndexFlatL2(EMBEDDING_DIM)
        self._faiss = faiss

        if os.path.exists(index_path):
            self._load()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, texts: List[str]) -> None:
        """Embed texts and add them to the FAISS index."""
        embeddings = self._embed(texts)
        self._index.add(np.array(embeddings, dtype="float32"))
        self._documents.extend(texts)
        self._save()
        print(f"[VectorRetriever] Ingested {len(texts)} documents. Total: {len(self._documents)}")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> List[Document]:
        """Return the top-k most similar documents to the query."""
        if self._index.ntotal == 0:
            print("[VectorRetriever] Warning: index is empty. Run --ingest first.")
            return []

        query_vec = np.array(self._embed([query]), dtype="float32")
        distances, indices = self._index.search(query_vec, min(self.top_k, self._index.ntotal))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append(
                Document(
                    content=self._documents[idx],
                    source="vector_db",
                    metadata={"l2_distance": float(dist)},
                )
            )
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({"documents": self._documents, "index": self._faiss.serialize_index(self._index)}, f)

    def _load(self) -> None:
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)
        self._documents = data["documents"]
        self._index = self._faiss.deserialize_index(data["index"])
        print(f"[VectorRetriever] Loaded index with {len(self._documents)} documents.")

    # ------------------------------------------------------------------
    # Embedding helper
    # ------------------------------------------------------------------

    def _embed(self, texts: List[str]) -> List[List[float]]:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        return [item.embedding for item in response.data]
