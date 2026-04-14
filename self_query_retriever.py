"""
Self-Querying Retriever — Natural Language → Metadata Filters
Day 23: Regulatory Compliance RAG System

WHY SELF-QUERYING FOR REGULATORY TEXT?
──────────────────────────────────────
Naive semantic search: "drug testing CDL drivers" → returns anything about drugs
Self-querying:         "drug testing CDL drivers" →
    filter: {regulation_type: "drug_alcohol_testing", applies_to: "cdl_driver"}
    + semantic search within filtered results

This is the difference between a generic search and a precision regulatory lookup.

The LLM reads our metadata schema and writes a structured query:
{
  "query": "pre-employment drug testing requirements",
  "filter": {
    "regulation_type": {"$eq": "drug_alcohol_testing"},
    "severity": {"$eq": "critical"}
  }
}

CRITICAL LESSON: Self-querying only works when your metadata schema is rich
and your AttributeInfo descriptions explain the domain. Garbage metadata = 
garbage filters. Regulatory documents are perfect for this pattern because
they have natural categorical structure (CFR part, regulation type, severity).
"""

import os
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_pinecone import PineconeVectorStore
from langchain_core.language_models import BaseLLM

from config import (
    REGULATORY_METADATA_FIELD_INFO,
    REGULATORY_DOCUMENT_DESCRIPTION,
    TOP_K_RETRIEVAL,
)


def build_self_query_retriever(
    vectorstore: PineconeVectorStore,
    llm: BaseLLM,
    top_k: int = TOP_K_RETRIEVAL,
    enable_limit: bool = True,
) -> SelfQueryRetriever:
    """
    Builds a SelfQueryRetriever over the regulatory vector store.

    The retriever uses the LLM to:
    1. Parse the user's natural language query
    2. Extract a semantic search component
    3. Construct metadata filters from the regulatory schema
    4. Execute a filtered vector search

    Args:
        vectorstore: Pinecone vector store with regulatory chunks
        llm:         LLM instance (used to generate structured queries)
        top_k:       Number of documents to retrieve
        enable_limit: Allow LLM to specify its own k in the query

    Returns:
        Configured SelfQueryRetriever
    """
    retriever = SelfQueryRetriever.from_llm(
        llm=llm,
        vectorstore=vectorstore,
        document_contents=REGULATORY_DOCUMENT_DESCRIPTION,
        metadata_field_info=REGULATORY_METADATA_FIELD_INFO,
        search_kwargs={"k": top_k},
        enable_limit=enable_limit,
        verbose=True,
    )

    print("[SelfQuery] ✅ Self-querying retriever initialized")
    print(f"[SelfQuery]    Metadata fields: {len(REGULATORY_METADATA_FIELD_INFO)}")
    print(f"[SelfQuery]    Top-K: {top_k}")
    return retriever


def test_self_query(retriever: SelfQueryRetriever) -> None:
    """
    Runs a set of test queries to validate the self-querying retriever.
    Useful for verifying metadata filters are being correctly constructed.
    """
    test_queries = [
        "What are the hours of service limits for truck drivers?",
        "Drug testing requirements before hiring a CDL driver",
        "Critical violations with fines over $10000",
        "Hazmat parking regulations for explosive materials",
        "Annual vehicle inspection requirements",
    ]

    print("\n" + "="*55)
    print("  Self-Querying Retriever — Test Queries")
    print("="*55)

    for query in test_queries:
        print(f"\n📋 Query: {query}")
        try:
            docs = retriever.invoke(query)
            print(f"   Retrieved: {len(docs)} documents")
            for doc in docs[:2]:
                section = doc.metadata.get("cfr_section", "?")
                reg_type = doc.metadata.get("regulation_type", "?")
                fine = doc.metadata.get("max_fine_usd", "?")
                print(f"   → 49 CFR §{section} | {reg_type} | max fine: ${fine:,}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
