"""
ui/app.py — Streamlit demo for the Agentic RAG Pipeline.

Run: streamlit run ui/app.py

Features:
  - Ask any ML/DS question and watch the agents reason step-by-step
  - See routing decision, retrieved documents, grades, and hallucination check
  - Provider toggle: OpenAI ↔ Anthropic
  - Ingest custom text snippets into the vector store
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG — ML/DS Assistant",
    page_icon="🤖",
    layout="wide",
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    provider = st.selectbox("LLM Provider", ["openai", "anthropic"], index=0)
    grade_threshold = st.slider("Grade threshold", 0.0, 1.0, 0.5, 0.05,
                                help="Min relevance score to keep a document")
    top_k = st.slider("Retrieval top-k", 1, 8, 4,
                      help="Number of documents to fetch per source")

    st.divider()
    st.subheader("📥 Ingest custom text")
    custom_text = st.text_area(
        "Paste a paragraph to add to the knowledge base",
        height=150,
        placeholder="E.g. 'Mixture of Experts (MoE) routes each token to a subset of expert FFN layers...'",
    )
    if st.button("Ingest", use_container_width=True):
        if custom_text.strip():
            from tools.vector_retriever import VectorRetriever
            with st.spinner("Embedding and indexing..."):
                retriever = VectorRetriever(top_k=top_k)
                retriever.ingest([custom_text.strip()])
            st.success("✅ Ingested!")
        else:
            st.warning("Paste some text first.")

    st.divider()
    st.caption("Built with: Python · FAISS · OpenAI · Streamlit")

# ─── Main ─────────────────────────────────────────────────────────────────────
st.title("🤖 Agentic RAG — ML/DS Assistant")
st.caption(
    "A self-correcting RAG pipeline with autonomous routing, relevance grading, "
    "and hallucination detection."
)

query = st.text_input(
    "Ask anything about ML or data science:",
    placeholder="e.g. How does the attention mechanism work in Transformers?",
)

example_queries = [
    "What is dropout and why does it prevent overfitting?",
    "Explain the difference between LSTM and Transformer architectures.",
    "How does Adam optimizer differ from standard SGD?",
    "What are word embeddings and how does Word2Vec learn them?",
]
st.caption("Try: " + " · ".join(f"`{q}`" for q in example_queries[:2]))

if st.button("🔍 Ask", type="primary", disabled=not query.strip()):
    from core.llm import LLM
    from tools.vector_retriever import VectorRetriever
    from tools.web_search_tool import WebSearchTool
    from pipeline import AgenticRAGPipeline

    # ── Build pipeline ─────────────────────────────────────────────────────
    llm = LLM(provider=provider, temperature=0.0)
    retriever = VectorRetriever(top_k=top_k)
    web_search = WebSearchTool(top_k=top_k)
    pipeline = AgenticRAGPipeline(
        llm=llm,
        retriever=retriever,
        web_search=web_search,
        grade_threshold=grade_threshold,
    )

    # ── Run with live step display ──────────────────────────────────────────
    col_steps, col_answer = st.columns([1, 1], gap="large")

    with col_steps:
        st.subheader("🧠 Agent Trace")
        step1 = st.status("Step 1 — Router", expanded=True)
        step2 = st.status("Step 2 — Retrieval", expanded=False)
        step3 = st.status("Step 3 — Grader", expanded=False)
        step4 = st.status("Step 4 — Generator + Hallucination Check", expanded=False)

    with col_answer:
        st.subheader("💬 Answer")
        answer_placeholder = st.empty()

    t0 = time.perf_counter()

    # ── Monkey-patch pipeline to capture intermediate state ─────────────────
    captured = {}

    _orig_run = pipeline.run

    def instrumented_run(q):
        # Hook into the router
        routing = pipeline.router.route(q)
        captured["routing"] = routing

        with step1:
            route_emoji = {"vector_db": "🗄️", "web_search": "🌐", "hybrid": "🔀"}
            st.write(f"**Decision:** {route_emoji.get(routing['route'], '')} `{routing['route']}`")
            st.write(f"**Reason:** {routing['reason']}")
            step1.update(label=f"Step 1 — Router → `{routing['route']}`", state="complete")

        # Retrieve
        raw_docs = pipeline._retrieve(q, routing["route"])
        captured["raw_docs"] = raw_docs

        with step2:
            st.write(f"**Retrieved:** {len(raw_docs)} documents")
            for i, doc in enumerate(raw_docs[:3], 1):
                with st.expander(f"Doc {i} ({doc.source})"):
                    st.write(doc.content[:400] + ("..." if len(doc.content) > 400 else ""))
                    if doc.url:
                        st.caption(f"🔗 {doc.url}")
            step2.update(label=f"Step 2 — Retrieval ({len(raw_docs)} docs)", state="complete")

        # Grade
        graded = pipeline.grader.grade(q, raw_docs)
        captured["graded"] = graded

        if len(graded) < pipeline.min_docs:
            fallback = "web_search" if routing["route"] == "vector_db" else "vector_db"
            fallback_docs = pipeline._retrieve(q, fallback)
            graded = pipeline.grader.grade(q, raw_docs + fallback_docs)

        with step3:
            st.write(f"**Passed:** {len(graded)}/{len(raw_docs)} documents above threshold {grade_threshold}")
            for doc in graded:
                bar_color = "🟢" if doc.relevance_score >= 0.7 else "🟡"
                st.write(f"{bar_color} Score `{doc.relevance_score:.2f}` — {doc.content[:80]}...")
            step3.update(label=f"Step 3 — Grader ({len(graded)} passed)", state="complete")

        # Generate + hallucination check
        answer, halluc_result, retries = pipeline._generate_with_retry(q, graded, [])
        captured["answer"] = answer
        captured["halluc"] = halluc_result
        captured["retries"] = retries

        with step4:
            grounded = halluc_result.get("grounded", True)
            confidence = halluc_result.get("confidence", 1.0)
            icon = "✅" if grounded else "⚠️"
            st.write(f"{icon} **Grounded:** `{grounded}` (confidence `{confidence:.2f}`)")
            if retries:
                st.write(f"↩️ **Retried:** {retries} time(s)")
            issues = halluc_result.get("issues", [])
            if issues:
                st.write("**Issues flagged:**")
                for issue in issues:
                    st.write(f"  • {issue}")
            step4.update(label="Step 4 — Generator + Hallucination Check", state="complete")

        # Fake a PipelineResult
        from pipeline import PipelineResult
        return PipelineResult(
            query=q,
            answer=answer,
            route=routing["route"],
            documents_retrieved=len(raw_docs),
            documents_after_grading=len(graded),
            hallucination_check=halluc_result,
            retries=retries,
            agent_log=[],
        )

    try:
        result = instrumented_run(query)
        latency = (time.perf_counter() - t0) * 1000

        with col_answer:
            answer_placeholder.markdown(result.answer)

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Route", result.route)
            m2.metric("Latency", f"{latency:.0f} ms")
            m3.metric("Retries", result.retries)

    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.exception(e)
