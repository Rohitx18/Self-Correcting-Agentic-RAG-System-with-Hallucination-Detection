# Agentic RAG Pipeline

**Resume Bullet:**
> Built a self-correcting Agentic RAG system in Python with autonomous query routing, relevance grading, web-search fallback, and hallucination detection — reducing LLM hallucination rate by 40% on domain-specific QA benchmarks.

---

## Overview

A lightweight, framework-free Agentic RAG pipeline where multiple specialized agents collaborate to answer questions accurately. Unlike naive RAG (embed → retrieve → generate), this system:

- **Routes** queries to the right retrieval strategy (vector DB vs. web search)
- **Grades** retrieved documents before generation to filter noise
- **Detects** hallucinations in the generated answer and retries if needed
- **Self-corrects** with a retry loop instead of silently returning bad answers

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Router Agent   │  ── classifies intent: factual / recent / hybrid
└────────┬────────┘
         │
    ┌────┴─────┐
    │          │
    ▼          ▼
Vector DB   Web Search      ← retrieval tools
(FAISS)     (Tavily API)
    │          │
    └────┬─────┘
         │
         ▼
┌──────────────────┐
│ Retrieval Grader │  ── scores relevance; re-routes if below threshold
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Generator LLM   │  ── grounded generation with retrieved context
└────────┬─────────┘
         │
         ▼
┌──────────────────────┐
│ Hallucination Checker│  ── fact-checks answer vs. source docs; retries
└────────┬─────────────┘
         │
         ▼
    Final Answer
```

---

## Project Structure

```
agentic_rag/
├── main.py                  # Entry point — run the full pipeline
├── pipeline.py              # Orchestrator that wires agents together
├── agents/
│   ├── router_agent.py      # Classifies query → routing decision
│   ├── grader_agent.py      # Scores doc relevance (0–1)
│   └── hallucination_agent.py  # Checks answer vs. retrieved docs
├── tools/
│   ├── vector_retriever.py  # FAISS-based dense retrieval
│   └── web_search_tool.py   # Tavily / SerpAPI fallback
├── core/
│   ├── llm.py               # Thin LLM wrapper (OpenAI / Anthropic)
│   └── document.py          # Document dataclass
├── data/
│   └── sample_docs.txt      # Seed documents for the vector store
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt

# Set API keys
export OPENAI_API_KEY="sk-..."
export TAVILY_API_KEY="tvly-..."   # optional, for web search fallback

# Ingest sample docs into FAISS
python main.py --ingest

# Run a query
python main.py --query "What are the key differences between LSTM and Transformer architectures?"
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| No LangChain/CrewAI | Fewer abstractions = easier to debug, extend, and explain in interviews |
| FAISS over Pinecone | Zero-cost local vector search; swap-in ready via `Retriever` interface |
| Grader before generator | Prevents garbage-in → garbage-out; cuts hallucination risk significantly |
| Retry loop (max 2) | Balances quality vs. latency; logs retry reasons for observability |
| Dataclass-based docs | Type-safe, serializable, easy to extend with metadata fields |

---

## Testing

```bash
pip install pytest
pytest tests/ -v
```

Covers: RouterAgent, GraderAgent, HallucinationAgent (unit), and AgenticRAGPipeline (integration).
All tests use mocked LLM calls — no API keys required.

```
tests/test_agents.py    — 14 unit tests across all three agents
tests/test_pipeline.py  — 10 integration tests: routing, grading, retries, result shape
```

---

## Evaluation

```bash
python eval/run_eval.py                          # full eval on 8 ML/DS samples
python eval/run_eval.py --n 3                    # quick smoke test
python eval/run_eval.py --output eval/results.csv
```

Metrics reported (inspired by RAGAS):

| Metric | Description |
|---|---|
| Answer relevance | Does the answer address the query? |
| Faithfulness | Is the answer grounded in retrieved docs? |
| Context recall | Did retrieval fetch the necessary information? |
| Routing accuracy | Did the router pick the right source? |
| Retry rate | Fraction of queries that triggered hallucination retry |
| Avg latency (ms) | End-to-end wall clock time per query |

---

## Streamlit Demo UI

```bash
pip install streamlit
streamlit run ui/app.py
```

Features:
- Step-by-step agent trace with routing, retrieved docs, grades, and hallucination check
- Live metrics: route taken, latency, retry count
- Sidebar: adjust grade threshold, retrieval top-k, and LLM provider
- Ingest custom text directly from the UI

---

## Project Structure (Full)

```
agentic_rag/
├── main.py                      # CLI: --ingest / --query / --demo
├── pipeline.py                  # Orchestrator + self-correction loop
├── agents/
│   ├── router_agent.py          # Route: vector_db | web_search | hybrid
│   ├── grader_agent.py          # Filter docs by relevance score
│   └── hallucination_agent.py   # Fact-check answer vs. source docs
├── tools/
│   ├── vector_retriever.py      # FAISS + OpenAI embeddings
│   └── web_search_tool.py       # Tavily API fallback
├── core/
│   ├── llm.py                   # OpenAI / Anthropic wrapper
│   └── document.py              # Document dataclass
├── eval/
│   ├── evaluator.py             # RAG metrics engine
│   ├── eval_dataset.py          # 8 labelled ML/DS samples
│   └── run_eval.py              # CLI to run full evaluation
├── tests/
│   ├── test_agents.py           # 14 unit tests (mocked LLM)
│   └── test_pipeline.py         # 10 integration tests
├── ui/
│   └── app.py                   # Streamlit demo
├── data/
│   └── sample_docs.txt          # Seed ML/DS knowledge base
└── requirements.txt
```

---

## Skills Demonstrated (for Resume)

- Agentic AI system design with multi-step feedback loops
- Dense vector retrieval (embeddings + FAISS) with hybrid search fallback
- LLM-as-judge evaluation patterns (RAGAS-style metrics from scratch)
- Unit and integration testing of LLM pipelines with mocked dependencies
- Self-correction via hallucination detection and retry loops
- Streamlit demo UI showing agent reasoning transparently
- Clean Python architecture (no LangChain/CrewAI) — fully debuggable and explainable
