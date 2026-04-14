"""
Regulatory Compliance RAG System — Streamlit UI
Day 23: 84-Day Agentic AI Engineer Blueprint

Run: streamlit run app.py
"""

import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FMCSA Regulatory Compliance RAG",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        border-left: 4px solid #e94560;
    }
    .citation-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-left: 4px solid #0f3460;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .critical-badge { background: #dc3545; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8em; }
    .serious-badge  { background: #fd7e14; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8em; }
    .minor-badge    { background: #28a745; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8em; }
    .fine-amount    { font-size: 1.2em; font-weight: bold; color: #dc3545; }
    .cfr-citation   { font-family: monospace; font-weight: bold; color: #0f3460; }
    .pattern-tag    { background: #e3f2fd; color: #1565c0; padding: 2px 6px; border-radius: 4px; font-size: 0.75em; margin: 2px; display: inline-block; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="color: white; margin: 0;">🚛 FMCSA Regulatory Compliance RAG</h1>
    <p style="color: #a0aec0; margin: 0.5rem 0 0 0;">
        Day 23 · Advanced RAG Patterns: Self-Querying + Contextual Compression + Citation Output
    </p>
</div>
""", unsafe_allow_html=True)

# ── RAG Pattern Badges ─────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
with col1: st.markdown('<span class="pattern-tag">🧩 Parent-Child Chunking</span>', unsafe_allow_html=True)
with col2: st.markdown('<span class="pattern-tag">🔍 Self-Querying Retriever</span>', unsafe_allow_html=True)
with col3: st.markdown('<span class="pattern-tag">✂️ Contextual Compression</span>', unsafe_allow_html=True)
with col4: st.markdown('<span class="pattern-tag">📋 Citation Grounding</span>', unsafe_allow_html=True)
with col5: st.markdown('<span class="pattern-tag">✅ Checklist Agent</span>', unsafe_allow_html=True)

st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    
    selected_model = st.text_input(
        "OpenRouter Model ID",
        value=os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free"),
        help="Paste any model ID from openrouter.ai/models — append :free for free tier.",
    )
    st.caption("Browse free models → [openrouter.ai/models?q=free](https://openrouter.ai/models?q=free)")

    top_k = st.slider("Documents to Retrieve", 2, 8, 3)
    show_debug = st.checkbox("Show Debug Info", value=False)
    
    st.markdown("---")
    st.subheader("📚 Quick Queries")
    example_queries = {
        "Hours of Service": "What are the maximum driving hours per day for property-carrying drivers?",
        "Pre-Employment Testing": "What drug tests are required before hiring a new CDL driver?",
        "Vehicle Inspection": "How often must commercial vehicles be inspected and what records are required?",
        "Hazmat Parking": "Where can a truck carrying explosives be parked overnight?",
        "Driver Qualification": "What are the minimum qualifications for a commercial truck driver?",
    }
    
    selected_example = st.selectbox("Load example query:", [""] + list(example_queries.keys()))
    
    st.markdown("---")
    st.markdown("**Day 23 · 84-Day Blueprint**")
    st.markdown("[GitHub: Yashwinn17](https://github.com/Yashwinn17)")
    st.markdown("[LinkedIn](https://linkedin.com/in/yashwin-vasanth)")


# ── Initialize Systems ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing RAG system...")
def initialize_rag_system(model: str, top_k: int):
    """
    RAG pipeline:
      - SelfQueryRetriever: LLM builds metadata filters from natural language (1 LLM call)
      - No contextual compression: avoids per-doc LLM calls that timeout on free models
      - Final answer: 1 LLM call
    Total: 2 LLM calls per query.
    """
    from llm_factory import get_llm
    from ingest_regulations import ingest
    from self_query_retriever import build_self_query_retriever

    llm = get_llm(temperature=0.0, model_override=model)
    vectorstore = ingest(use_sample_data=True)
    retriever = build_self_query_retriever(vectorstore, llm, top_k=top_k)
    return llm, retriever, vectorstore


# ── Main Query Interface ───────────────────────────────────────────────────────
query_col, _ = st.columns([3, 1])

with query_col:
    # Pre-fill with example if selected
    default_query = ""
    if selected_example and selected_example in example_queries:
        default_query = example_queries[selected_example]

    query = st.text_area(
        "🔍 Ask a regulatory question:",
        value=default_query,
        height=100,
        placeholder="e.g., 'What are the hours of service limits for property-carrying drivers?'",
    )

mode_col1, mode_col2, mode_col3 = st.columns([1, 1, 2])
with mode_col1:
    run_query = st.button("🔍 Search Regulations", type="primary", use_container_width=True)
with mode_col2:
    run_checklist = st.button("✅ Generate Checklist", use_container_width=True)

# ── Execute ────────────────────────────────────────────────────────────────────
if (run_query or run_checklist) and query.strip():
    
    # Check for API key
    if not os.getenv("PINECONE_API_KEY"):
        st.error("""
        **Pinecone API key not configured.**

        Add to your `.env` file:
        ```
        PINECONE_API_KEY=your_key_here
        OPENROUTER_API_KEY=your_openrouter_key
        ```
        Then restart the app.
        """)
        st.stop()
    
    try:
        with st.spinner("Initializing RAG system..."):
            llm, retriever, vectorstore = initialize_rag_system(selected_model, top_k)

        with st.spinner("🔍 Self-querying retriever constructing metadata filters..."):
            from citation_formatter import extract_citations, build_cited_context

            docs = retriever.invoke(query)

            # Fallback: self-query filters were too strict — use plain similarity search
            if not docs:
                if show_debug:
                    st.info("Self-query returned 0 results — falling back to similarity search.")
                docs = vectorstore.similarity_search(query, k=top_k)

            citations = extract_citations(docs)

        if not citations:
            st.warning("No relevant regulations found. Try rephrasing your query.")
            st.stop()

        # ── Display Citations ──────────────────────────────────────────────────
        st.subheader(f"📋 Found {len(citations)} Relevant Regulation(s)")
        
        for citation in citations:
            severity_badge = {
                "critical": '<span class="critical-badge">CRITICAL</span>',
                "serious":  '<span class="serious-badge">SERIOUS</span>',
                "minor":    '<span class="minor-badge">MINOR</span>',
            }.get(citation.severity, "")
            
            with st.expander(
                f"{citation.cfr_citation} — {citation.short_title}",
                expanded=True,
            ):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.markdown(f"**CFR Citation:** `{citation.cfr_citation}`")
                    st.markdown(f"**Type:** {citation.regulation_type.replace('_', ' ').title()}")
                with col_b:
                    st.markdown(f"**Severity:** {citation.severity.upper()}")
                    st.markdown(f"**Applies to:** {citation.applies_to.replace('_', ' ').title()}")
                with col_c:
                    st.markdown(f"**Max Fine:**")
                    st.markdown(f"<span class='fine-amount'>${citation.max_fine_usd:,}</span>", unsafe_allow_html=True)
                
                st.markdown("**Relevant Text:**")
                st.markdown(f"> {citation.relevant_text[:600]}...")

        st.markdown("---")

        # ── LLM Answer with Citations ──────────────────────────────────────────
        if run_query:
            st.subheader("💬 Regulatory Answer")
            
            cited_context = build_cited_context(citations)
            
            qa_prompt = f"""You are an FMCSA regulatory compliance expert.

TASK:
1. COMPRESS each regulation below — extract only the sentences directly relevant to the question (contextual compression). Discard boilerplate.
2. Using only the compressed passages, answer the question with a precise CFR citation for every claim.

QUESTION: {query}

REGULATORY CONTEXT:
{cited_context}

FORMAT:
- Answer the question concisely, citing [49 CFR §X.Y] for every claim.
- Ignore any retrieved text that is not relevant to the question."""

            with st.spinner("Generating cited answer..."):
                answer = llm.invoke(qa_prompt)
                answer_text = answer.content if hasattr(answer, "content") else str(answer)
            
            st.markdown(answer_text)

        # ── Compliance Checklist ───────────────────────────────────────────────
        if run_checklist:
            st.subheader("✅ Compliance Checklist")
            
            from compliance_checklist import generate_compliance_checklist
            
            with st.spinner("Generating actionable compliance checklist..."):
                topic = query[:80] + "..." if len(query) > 80 else query
                checklist = generate_compliance_checklist(topic, citations, llm)
            
            st.markdown(checklist)
            
            st.download_button(
                "📥 Download Checklist",
                data=checklist,
                file_name=f"compliance_checklist_{topic[:30].replace(' ', '_')}.md",
                mime="text/markdown",
            )

    except Exception as e:
        st.error(f"Error: {e}")
        if show_debug:
            st.exception(e)

elif (run_query or run_checklist) and not query.strip():
    st.warning("Please enter a regulatory question.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "**Day 23 of 84** · Built by [@yashwin-vasanth](https://linkedin.com/in/yashwin-vasanth) · "
    "Stack: LangChain + Pinecone + SelfQueryRetriever + Contextual Compression"
)
