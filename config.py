"""
Config — Regulatory domain metadata schema & constants
Day 23: Regulatory Compliance RAG System
"""

from langchain_classic.chains.query_constructor.schema import AttributeInfo

# ── Pinecone ────────────────────────────────────────────────────────────────
PINECONE_INDEX_NAME = "fmcsa-regulations"
PINECONE_NAMESPACE  = "fmcsa-dot"
EMBEDDING_DIMENSION = 768  # all-mpnet-base-v2

# ── Chunking ────────────────────────────────────────────────────────────────
PARENT_CHUNK_SIZE   = 2000   # characters — full regulatory section
CHILD_CHUNK_SIZE    = 400    # characters — specific clause/subsection
CHUNK_OVERLAP       = 80

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_RETRIEVAL     = 6
COMPRESSION_TOP_K   = 3

# ── Self-Query Metadata Schema ───────────────────────────────────────────────
# This is the KEY to self-querying: we encode domain knowledge as structured
# metadata so the LLM can construct precise filters from natural language.

REGULATORY_METADATA_FIELD_INFO = [
    AttributeInfo(
        name="cfr_title",
        description="Title of the Code of Federal Regulations. 49 = Transportation.",
        type="integer",
    ),
    AttributeInfo(
        name="cfr_part",
        description=(
            "CFR Part number. Key parts: "
            "382=Drug & Alcohol Testing, "
            "383=CDL Requirements, "
            "390=General FMCSA Regulations, "
            "391=Driver Qualifications, "
            "392=Driving of Commercial Motor Vehicles, "
            "393=Parts & Accessories, "
            "395=Hours of Service, "
            "396=Inspection/Repair/Maintenance, "
            "397=Hazmat Transportation."
        ),
        type="integer",
    ),
    AttributeInfo(
        name="cfr_section",
        description="CFR section number within the part (e.g., 395.3, 382.301).",
        type="string",
    ),
    AttributeInfo(
        name="regulation_type",
        description=(
            "Category of regulation. One of: "
            "'hours_of_service', 'drug_alcohol_testing', 'driver_qualifications', "
            "'vehicle_inspection', 'hazmat', 'cdl_requirements', 'general_safety'."
        ),
        type="string",
    ),
    AttributeInfo(
        name="severity",
        description=(
            "Violation severity level based on FMCSA fine schedule. "
            "One of: 'critical' (out-of-service, $10K+), "
            "'serious' ($1K-$10K), 'minor' (warning-$1K)."
        ),
        type="string",
    ),
    AttributeInfo(
        name="max_fine_usd",
        description="Maximum federal fine in USD for violating this regulation.",
        type="integer",
    ),
    AttributeInfo(
        name="applies_to",
        description=(
            "Who this regulation applies to. One or more of: "
            "'property_carrier', 'passenger_carrier', 'hazmat_carrier', "
            "'cdl_driver', 'employer', 'all'."
        ),
        type="string",
    ),
    AttributeInfo(
        name="effective_date",
        description="Year this regulation or amendment became effective.",
        type="integer",
    ),
]

REGULATORY_DOCUMENT_DESCRIPTION = (
    "FMCSA and DOT federal regulations governing commercial motor vehicle (CMV) "
    "operations in the United States. Covers hours of service, drug and alcohol "
    "testing, driver qualifications, vehicle inspection and maintenance, hazardous "
    "materials transportation, and CDL requirements. Each document is a specific "
    "section or subsection of the Code of Federal Regulations (49 CFR)."
)

# ── Citation Format ──────────────────────────────────────────────────────────
def format_cfr_citation(metadata: dict) -> str:
    """Formats a clean CFR citation string from chunk metadata."""
    title   = metadata.get("cfr_title", "49")
    part    = metadata.get("cfr_part", "?")
    section = metadata.get("cfr_section", "")
    return f"49 CFR §{part}.{section}" if section else f"49 CFR Part {part}"
