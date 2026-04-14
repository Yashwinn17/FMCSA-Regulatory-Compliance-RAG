"""
Tests — Self-Querying Retriever + Citation Output
Day 23: Regulatory Compliance RAG System

Run: pytest tests/test_retrieval.py -v
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.retrieval.citation_formatter import (
    RegulatoryCitation,
    extract_citations,
    build_cited_context,
)
from src.ingestion.chunking_strategy import RegulatoryChunkingStrategy


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_DOC = Document(
    page_content="§ 395.3 Maximum driving time: No driver shall drive more than 11 cumulative hours following 10 consecutive hours off duty.",
    metadata={
        "cfr_title": 49,
        "cfr_part": 395,
        "cfr_section": "395.3",
        "regulation_type": "hours_of_service",
        "severity": "critical",
        "max_fine_usd": 16000,
        "applies_to": "property_carrier",
        "effective_date": 2020,
        "source": "49 CFR Part 395",
        "short_title": "Maximum Driving Time — Property-Carrying Vehicles",
    },
)

SAMPLE_DOC_2 = Document(
    page_content="§ 382.301 Pre-employment testing. Prior to the first time a driver performs safety-sensitive functions, the driver shall undergo testing for controlled substances.",
    metadata={
        "cfr_title": 49,
        "cfr_part": 382,
        "cfr_section": "382.301",
        "regulation_type": "drug_alcohol_testing",
        "severity": "critical",
        "max_fine_usd": 25000,
        "applies_to": "employer",
        "effective_date": 2001,
        "source": "49 CFR Part 382",
        "short_title": "Pre-Employment Drug Testing Requirements",
    },
)


# ── Citation Formatter Tests ───────────────────────────────────────────────────

class TestCitationFormatter:

    def test_extract_citations_basic(self):
        docs = [SAMPLE_DOC]
        citations = extract_citations(docs)
        assert len(citations) == 1
        assert citations[0].cfr_citation == "49 CFR §395.3"
        assert citations[0].cfr_part == 395
        assert citations[0].max_fine_usd == 16000
        assert citations[0].severity == "critical"

    def test_extract_citations_deduplication(self):
        """Same CFR section should not appear twice."""
        docs = [SAMPLE_DOC, SAMPLE_DOC]  # duplicate
        citations = extract_citations(docs)
        assert len(citations) == 1

    def test_extract_citations_severity_sort(self):
        """Critical violations should sort before serious."""
        serious_doc = Document(
            page_content="Inspection required annually.",
            metadata={
                "cfr_section": "396.17",
                "cfr_part": 396,
                "severity": "serious",
                "max_fine_usd": 10000,
                "regulation_type": "vehicle_inspection",
                "applies_to": "property_carrier",
                "short_title": "Periodic Inspection",
                "source": "49 CFR Part 396",
            },
        )
        docs = [serious_doc, SAMPLE_DOC_2]  # serious first, then critical
        citations = extract_citations(docs)
        assert citations[0].severity == "critical"
        assert citations[1].severity == "serious"

    def test_build_cited_context_empty(self):
        context = build_cited_context([])
        assert "No relevant" in context

    def test_build_cited_context_with_citations(self):
        docs = [SAMPLE_DOC, SAMPLE_DOC_2]
        citations = extract_citations(docs)
        context = build_cited_context(citations)
        assert "REGULATION 1:" in context
        assert "REGULATION 2:" in context
        assert "49 CFR §395.3" in context

    def test_citation_to_display_string(self):
        docs = [SAMPLE_DOC]
        citations = extract_citations(docs)
        display = citations[0].to_display_string()
        assert "$16,000" in display
        assert "CRITICAL" in display.upper()

    def test_citation_to_context_string(self):
        docs = [SAMPLE_DOC]
        citations = extract_citations(docs)
        context_str = citations[0].to_context_string()
        assert "49 CFR §395.3" in context_str
        assert "$16,000" in context_str


# ── Chunking Strategy Tests ───────────────────────────────────────────────────

class TestChunkingStrategy:

    def test_creates_parent_and_child_chunks(self):
        strategy = RegulatoryChunkingStrategy()
        docs = [SAMPLE_DOC, SAMPLE_DOC_2]
        parents, children = strategy.create_parent_child_pairs(docs)
        assert len(parents) >= 1
        assert len(children) >= 1

    def test_child_chunks_inherit_metadata(self):
        strategy = RegulatoryChunkingStrategy()
        docs = [SAMPLE_DOC]
        parents, children = strategy.create_parent_child_pairs(docs)
        for child in children:
            assert "cfr_section" in child.metadata
            assert child.metadata["chunk_type"] == "child"
            assert "parent_id" in child.metadata

    def test_parent_chunks_have_doc_id(self):
        strategy = RegulatoryChunkingStrategy()
        docs = [SAMPLE_DOC]
        parents, children = strategy.create_parent_child_pairs(docs)
        for parent in parents:
            assert "doc_id" in parent.metadata
            assert parent.metadata["chunk_type"] == "parent"

    def test_child_chunks_smaller_than_parent(self):
        """Child chunks should be at most CHILD_CHUNK_SIZE characters."""
        from src.utils.config import CHILD_CHUNK_SIZE
        strategy = RegulatoryChunkingStrategy()
        
        # Create a long document
        long_doc = Document(
            page_content=" ".join(["regulation text"] * 300),
            metadata={
                "cfr_section": "395.3",
                "cfr_part": 395,
                "severity": "critical",
                "regulation_type": "hours_of_service",
                "max_fine_usd": 16000,
                "applies_to": "property_carrier",
            },
        )
        parents, children = strategy.create_parent_child_pairs([long_doc])
        
        for child in children:
            # Allow small overlap tolerance
            assert len(child.page_content) <= CHILD_CHUNK_SIZE + 100


# ── Metadata Schema Tests ──────────────────────────────────────────────────────

class TestMetadataSchema:

    def test_all_required_fields_defined(self):
        from src.utils.config import REGULATORY_METADATA_FIELD_INFO
        field_names = [f.name for f in REGULATORY_METADATA_FIELD_INFO]
        required = ["cfr_part", "regulation_type", "severity", "max_fine_usd", "applies_to"]
        for field in required:
            assert field in field_names, f"Missing required metadata field: {field}"

    def test_document_description_not_empty(self):
        from src.utils.config import REGULATORY_DOCUMENT_DESCRIPTION
        assert len(REGULATORY_DOCUMENT_DESCRIPTION) > 50

    def test_citation_format_helper(self):
        from src.utils.config import format_cfr_citation
        meta = {"cfr_title": 49, "cfr_part": 395, "cfr_section": "395.3"}
        result = format_cfr_citation(meta)
        assert result == "49 CFR §395.3"

    def test_citation_format_part_only(self):
        from src.utils.config import format_cfr_citation
        meta = {"cfr_title": 49, "cfr_part": 382, "cfr_section": ""}
        result = format_cfr_citation(meta)
        assert "382" in result
