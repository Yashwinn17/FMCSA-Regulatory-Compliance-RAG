"""
LLM Factory — OpenRouter
Day 23: Regulatory Compliance RAG System
"""

import os
from langchain_core.language_models import BaseLLM


def get_llm(temperature: float = 0.0, model_override: str = None) -> BaseLLM:
    """
    Returns an LLM instance via OpenRouter (OpenAI-compatible API).
    temperature=0.0 default — critical for regulatory precision.
    """
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "[LLMFactory] ❌ OPENROUTER_API_KEY not set. "
            "Get a free key at openrouter.ai and add it to your .env file."
        )

    model = model_override or os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free")

    llm = ChatOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        model=model,
        temperature=temperature,
    )
    print(f"[LLMFactory] ✅ Using OpenRouter: {model}")
    return llm


def get_embeddings():
    """
    Returns embedding model.
    Uses HuggingFace (free, local) — no API key needed.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print(f"[LLMFactory] ✅ Embeddings: {model}")
        return embeddings
    except Exception as e:
        raise RuntimeError(f"[LLMFactory] ❌ Embedding model failed: {e}")
