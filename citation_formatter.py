"""
Citation Formatter — Precise CFR Citations from Retrieved Documents
Day 23: Regulatory Compliance RAG System
"""

from typing import List
from langchain_core.documents import Document
from dataclasses import dataclass


@dataclass
class RegulatoryCitation:
    """Structured citation from a retrieved regulatory document."""
    cfr_citation:    str
    cfr_part:        int
    cfr_section:     str
    short_title:     str
    regulation_type: str
    severity:        str
    max_fine_usd:    int
    applies_to:      str
    relevant_text:   str
    source:          str

    def to_display_string(self) -> str:
        fine_str = f"${self.max_fine_usd:,}" if self.max_fine_usd else "N/A"
        return (
            f"📋 **{self.cfr_citation}** — {self.short_title}\n"
            f"   Type: {self.regulation_type.replace('_', ' ').title()} | "
            f"Severity: {self.severity.upper()} | Max Fine: {fine_str}\n"
            f"   Applies to: {self.applies_to.replace('_', ' ').title()}\n\n"
            f"   *Relevant text:* {self.relevant_text[:300]}..."
        )

    def to_context_string(self) -> str:
        return (
            f"[SOURCE: {self.cfr_citation} | {self.short_title} | "
            f"Max Fine: ${self.max_fine_usd:,}]\n"
            f"{self.relevant_text}\n"
        )


def extract_citations(documents: List[Document]) -> List[RegulatoryCitation]:
    citations = []
    seen_sections = set()

    for doc in documents:
        meta = doc.metadata
        section = meta.get("cfr_section", "unknown")
        if section in seen_sections:
            continue
        seen_sections.add(section)

        part = meta.get("cfr_part", 0)
        cfr_citation = f"49 CFR §{section}" if section != "unknown" else f"49 CFR Part {part}"

        citations.append(RegulatoryCitation(
            cfr_citation    = cfr_citation,
            cfr_part        = part,
            cfr_section     = section,
            short_title     = meta.get("short_title", "Federal Regulation"),
            regulation_type = meta.get("regulation_type", "general"),
            severity        = meta.get("severity", "unknown"),
            max_fine_usd    = meta.get("max_fine_usd", 0),
            applies_to      = meta.get("applies_to", "all"),
            relevant_text   = doc.page_content.strip(),
            source          = meta.get("source", cfr_citation),
        ))

    severity_order = {"critical": 0, "serious": 1, "minor": 2, "unknown": 3}
    citations.sort(key=lambda c: severity_order.get(c.severity, 3))
    return citations


def build_cited_context(citations: List[RegulatoryCitation]) -> str:
    if not citations:
        return "No relevant regulations found."
    context_parts = [
        f"REGULATION {i}:\n{c.to_context_string()}"
        for i, c in enumerate(citations, 1)
    ]
    return "\n\n".join(context_parts)
