"""
Contextual Compression Retriever
Day 23: Regulatory Compliance RAG System

WHY CONTEXTUAL COMPRESSION?
───────────────────────────
Problem: Even well-retrieved regulatory chunks contain boilerplate,
         definitions, and clauses that don't answer the specific question.

Example:
  Query: "How many hours can a driver drive per day?"
  
  Retrieved chunk (400 chars) includes:
    - The 11-hour rule ← RELEVANT
    - The 14-hour window ← RELEVANT  
    - Sleeper berth provisions ← NOT RELEVANT to this specific question
    - Definitions section ← NOT RELEVANT

Contextual compression: The LLMChainExtractor reads each retrieved document
and extracts ONLY the passages relevant to the original query.

Result: Cleaner context → More precise answers → Fewer hallucinations
        Also reduces token usage in the final LLM call.

PIPELINE:
  SelfQueryRetriever (get 6 docs)
       ↓
  LLMChainExtractor (compress each doc to relevant passages)
       ↓
  LLMChainFilter (optionally drop irrelevant docs entirely)
       ↓
  3 compressed, relevant passages → QA chain
"""

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.chain_extract import LLMChainExtractor
from langchain_classic.retrievers.document_compressors.chain_filter import LLMChainFilter
from langchain_core.retrievers import BaseRetriever
from langchain_core.language_models import BaseLLM

from config import COMPRESSION_TOP_K


def build_compression_retriever(
    base_retriever: BaseRetriever,
    llm: BaseLLM,
    use_filter: bool = False,
) -> ContextualCompressionRetriever:
    """
    Wraps a base retriever with contextual compression.

    Args:
        base_retriever: The SelfQueryRetriever (or any retriever)
        llm:            LLM for compression (can be a cheaper/faster model)
        use_filter:     If True, uses LLMChainFilter (drops irrelevant docs)
                        instead of LLMChainExtractor (compresses docs)

    Returns:
        ContextualCompressionRetriever

    Note: LLMChainExtractor is preferred for regulatory text because
    we want to COMPRESS (extract relevant clauses), not FILTER (drop docs).
    Regulatory answers often span multiple partially-relevant sections.
    """
    if use_filter:
        # LLMChainFilter: binary decision — keep or drop each document
        compressor = LLMChainFilter.from_llm(llm)
        mode = "filter"
    else:
        # LLMChainExtractor: extracts relevant passages from each document
        # Better for regulatory text — keeps the precise clause, drops the rest
        compressor = LLMChainExtractor.from_llm(llm)
        mode = "extract"

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    print(f"[Compression] ✅ Contextual compression retriever ready (mode: {mode})")
    return compression_retriever


def get_compressed_docs_with_debug(
    compression_retriever: ContextualCompressionRetriever,
    query: str,
) -> list:
    """
    Retrieves and compresses documents, logging compression ratio.
    Useful for debugging and demonstrating the pattern's value.
    """
    # Get raw docs from base retriever
    base_docs = compression_retriever.base_retriever.invoke(query)
    raw_char_count = sum(len(d.page_content) for d in base_docs)

    # Get compressed docs
    compressed_docs = compression_retriever.invoke(query)
    compressed_char_count = sum(len(d.page_content) for d in compressed_docs)

    ratio = (1 - compressed_char_count / raw_char_count) * 100 if raw_char_count else 0
    print(f"\n[Compression] Raw: {raw_char_count} chars → Compressed: {compressed_char_count} chars")
    print(f"[Compression] Reduction: {ratio:.1f}% — fewer tokens sent to LLM")

    return compressed_docs
