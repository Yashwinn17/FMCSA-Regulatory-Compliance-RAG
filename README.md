# Day 23 — Regulatory Compliance RAG System 🚛⚖️

**84-Day Agentic AI Engineer Blueprint | Week 4 | Advanced RAG Patterns**

> Trucking companies face **$10,000+ fines** per FMCSA violation. This system gives fleet managers precise regulatory citations in seconds — not hours of legal research.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
SelfQueryRetriever ──► Metadata Filter Construction
    │                      (reg_type, severity, cfr_part)
    ▼
Pinecone Vector Store
    │  (Parent-Child Chunked FMCSA/DOT Regulations)
    ▼
Contextual Compression
    │  (LLMChainExtractor — strips irrelevant passages)
    ▼
Precise Citation Output
    │  (CFR Part · Section · Subsection · Fine Amount)
    ▼
Compliance Checklist Generator ← Bonus Agent
```

## 🔑 Key RAG Patterns Implemented

| Pattern | Implementation |
|---|---|
| **Parent-Child Chunking** | Large regulatory sections → child chunks retain parent context |
| **Contextual Compression** | LLMChainExtractor removes noise from retrieved docs |
| **Self-Querying Retriever** | Natural language → metadata filters (reg type, severity, CFR part) |
| **Citation-Aware Output** | Every answer anchors to exact CFR citation |
| **Compliance Checklist Agent** | Derives actionable checklists from retrieved regulations |

## 🚀 Quick Start

```bash
# 1. Clone & install
git clone https://github.com/Yashwinn17/day23-regulatory-rag
cd day23-regulatory-rag
pip install -r requirements.txt

# 2. Set environment variables
cp .env.example .env
# Add: PINECONE_API_KEY, GROQ_API_KEY (or OPENAI_API_KEY), PINECONE_INDEX

# 3. Ingest regulations
python src/ingestion/ingest_regulations.py

# 4. Launch the app
streamlit run app.py
```

## 📁 Project Structure

```
day23-regulatory-compliance-rag/
├── src/
│   ├── ingestion/
│   │   ├── ingest_regulations.py     # PDF/text → parent-child chunks → Pinecone
│   │   └── chunking_strategy.py      # ParentDocumentRetriever setup
│   ├── retrieval/
│   │   ├── self_query_retriever.py   # SelfQueryRetriever + metadata schema
│   │   ├── compression_retriever.py  # Contextual compression pipeline
│   │   └── citation_formatter.py    # Formats CFR citations from metadata
│   ├── agents/
│   │   └── compliance_checklist.py   # Checklist generator agent
│   └── utils/
│       ├── llm_factory.py            # Ollama → Groq fallback
│       └── config.py
├── data/
│   └── sample_regulations/           # Sample FMCSA/DOT regulation texts
├── tests/
│   └── test_retrieval.py
├── app.py                            # Streamlit UI
├── .env.example
└── requirements.txt
```

## 🧪 Example Queries

```
"What are the hours of service limits for property-carrying drivers?"
→ 49 CFR §395.3 — 11-hour driving limit, 14-hour window, 60/70-hour rule
→ Fine: Up to $16,000 per violation

"What drug testing is required before hiring a CDL driver?"
→ 49 CFR §382.301 — Pre-employment testing mandatory before first drive
→ Fine: Up to $10,000 per driver

"What brake inspection intervals are required for CMVs?"
→ 49 CFR §396.17 — Periodic inspection every 12 months
→ Fine: Up to $16,000 per vehicle out of service
```

## 💡 The 5 RAG Patterns That Separate Toy Demos from Production Systems

1. **Parent-Child Chunking** — Small chunks for precise retrieval, large chunks for rich context
2. **Self-Querying Retriever** — LLM constructs metadata filters from natural language
3. **Contextual Compression** — Only return the passage that actually answers the question
4. **Citation Grounding** — Every claim anchors to a source; hallucinations become detectable
5. **Domain Metadata Schemas** — Encode domain knowledge (CFR part, severity, reg type) into vector store structure

## 🛠️ Tech Stack

- **LangChain** — RAG orchestration, SelfQueryRetriever, ParentDocumentRetriever
- **Pinecone** — Vector store with metadata filtering
- **Groq (Llama 70B)** — LLM backbone (Ollama fallback for local)
- **Streamlit** — UI
- **FMCSA/DOT** — 49 CFR regulations (Hours of Service, Drug Testing, Vehicle Inspection, Hazmat)

---

*Day 23 of 84 | [@yashwin-vasanth](https://linkedin.com/in/yashwin-vasanth) | #AgenticAI #RAG #LangChain*
