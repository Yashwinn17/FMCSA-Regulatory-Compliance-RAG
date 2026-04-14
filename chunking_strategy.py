"""
Chunking Strategy — Parent-Child Chunking for Regulatory Docs
Day 23: Regulatory Compliance RAG System

WHY PARENT-CHILD CHUNKING FOR REGULATIONS?
─────────────────────────────────────────
Regulatory text has a natural hierarchy:
  Part 395 (Hours of Service)
    └── §395.3 (Maximum driving time — property)
          └── (a)(1) 11-hour driving limit
          └── (a)(2) 14-hour on-duty window
          └── (b) 60/70-hour rules

Small child chunks = precise retrieval (we find the exact clause)
Large parent chunks = rich context (we return the full section for accurate answers)

Without parent-child chunking, you either:
  - Chunk too small → retrieve fragments, lose regulatory context
  - Chunk too large → dilute the embedding, retrieve wrong sections
"""

import os
from typing import List, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE, CHUNK_OVERLAP


class RegulatoryChunkingStrategy:
    """
    Creates parent-child chunk pairs from regulatory documents.

    Each regulatory section becomes:
      - 1 parent document (full section, stored in docstore)
      - N child documents (clauses/subsections, embedded in Pinecone)

    Child chunks store parent_id in metadata so we can fetch
    the parent context at retrieval time.
    """

    def __init__(self):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n\n", "\n\n", "\n", " "],
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " "],
        )

    def create_parent_child_pairs(
        self, documents: List[Document]
    ) -> Tuple[List[Document], List[Document]]:
        """
        Returns (parent_docs, child_docs).
        Parent docs → InMemoryStore (docstore)
        Child docs  → Pinecone (vector store)
        """
        parent_docs: List[Document] = []
        child_docs:  List[Document] = []

        for doc in documents:
            # Split into parent chunks (full sections)
            parents = self.parent_splitter.split_documents([doc])

            for i, parent in enumerate(parents):
                parent_id = f"{doc.metadata.get('cfr_section', 'unknown')}__parent_{i}"
                parent.metadata["doc_id"] = parent_id
                parent.metadata["chunk_type"] = "parent"
                parent_docs.append(parent)

                # Split each parent into child chunks (specific clauses)
                children = self.child_splitter.split_documents([parent])
                for j, child in enumerate(children):
                    child.metadata["parent_id"]  = parent_id
                    child.metadata["chunk_type"] = "child"
                    child.metadata["child_index"] = j
                    # Inherit all regulatory metadata from parent
                    child.metadata.update({
                        k: v for k, v in parent.metadata.items()
                        if k not in ("doc_id", "chunk_type", "child_index")
                    })
                    child_docs.append(child)

        print(
            f"[Chunking] Created {len(parent_docs)} parent chunks "
            f"→ {len(child_docs)} child chunks"
        )
        return parent_docs, child_docs


def load_regulation_documents(data_dir: str) -> List[Document]:
    """
    Loads regulatory text files from data/sample_regulations/.
    Each .txt file should have YAML-style frontmatter for metadata.
    """
    from langchain_community.document_loaders import DirectoryLoader, TextLoader

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    raw_docs = loader.load()
    print(f"[Loader] Loaded {len(raw_docs)} regulation files from {data_dir}")
    return raw_docs
