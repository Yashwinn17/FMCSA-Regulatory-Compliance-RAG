"""
Compliance Checklist Generator Agent
Day 23: Regulatory Compliance RAG System — NEXT LEVEL Feature

Takes retrieved regulatory citations and generates actionable compliance
checklists that fleet managers can actually use.

Pattern: RAG retrieval → structured extraction → checklist synthesis
This is one step beyond Q&A — it's turning regulations into action.
"""

import os
from typing import List
from langchain_core.language_models import BaseLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from citation_formatter import RegulatoryCitation, build_cited_context


CHECKLIST_SYSTEM_PROMPT = """You are an FMCSA regulatory compliance expert and fleet safety consultant.
Your task is to convert regulatory text into concrete, actionable compliance checklists.

Rules:
- Every checklist item must be specific and verifiable (not vague like "ensure compliance")
- Include WHO is responsible (driver, dispatcher, safety manager, owner-operator)
- Include WHEN each action must occur (before trip, daily, weekly, annually, etc.)
- Include CONSEQUENCE of non-compliance where known
- Format as a numbered checklist with clear checkboxes
- Group by responsible party if multiple parties involved
- Be concise — fleet managers need to act, not read essays
"""

CHECKLIST_HUMAN_PROMPT = """Based on the following federal regulations, generate a compliance checklist.

QUERY TOPIC: {topic}

RELEVANT REGULATIONS:
{regulatory_context}

Generate a practical compliance checklist with the following structure:

## ✅ Compliance Checklist: {topic}

### 📋 Required Actions
[numbered checklist items — specific, verifiable, time-bound]

### 👤 Responsible Parties
[who must ensure each category of compliance]

### ⚠️ Non-Compliance Risks
[fines and consequences summarized from the regulations]

### 📁 Documentation Required
[what records must be kept and for how long]

Make every item concrete and actionable. A fleet manager should be able to hand this to a driver or dispatcher immediately."""


def build_checklist_chain(llm: BaseLLM):
    """Builds the checklist generation chain."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", CHECKLIST_SYSTEM_PROMPT),
        ("human", CHECKLIST_HUMAN_PROMPT),
    ])
    return prompt | llm | StrOutputParser()


def generate_compliance_checklist(
    topic: str,
    citations: List[RegulatoryCitation],
    llm: BaseLLM,
) -> str:
    """
    Generates an actionable compliance checklist from retrieved citations.

    Args:
        topic:     The compliance topic (e.g., "Hours of Service")
        citations: Retrieved and formatted regulatory citations
        llm:       LLM instance

    Returns:
        Formatted markdown compliance checklist
    """
    if not citations:
        return "❌ No relevant regulations found for checklist generation."

    regulatory_context = build_cited_context(citations)
    chain = build_checklist_chain(llm)

    print(f"\n[Checklist] Generating compliance checklist for: {topic}")
    checklist = chain.invoke({
        "topic": topic,
        "regulatory_context": regulatory_context,
    })

    return checklist


# ── Pre-built checklists for common trucking compliance scenarios ─────────────
COMMON_COMPLIANCE_TOPICS = [
    "Hours of Service — Property-Carrying Drivers",
    "Pre-Employment Driver Qualification",
    "Annual Vehicle Inspection",
    "Hazardous Materials Transport Safety",
    "Drug & Alcohol Testing Program Setup",
    "Electronic Logging Device (ELD) Compliance",
]
