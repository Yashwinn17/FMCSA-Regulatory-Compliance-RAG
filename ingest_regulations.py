"""
Ingest Regulations — FMCSA/DOT Regulatory Text → Pinecone
Day 23: Regulatory Compliance RAG System

Run this once to build the vector store index.
Usage: python ingest_regulations.py
"""

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document

from chunking_strategy import RegulatoryChunkingStrategy, load_regulation_documents
from llm_factory import get_embeddings
from config import (
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    EMBEDDING_DIMENSION,
)

# ── Sample regulation documents (inline for demo) ───────────────────────────
# In production, load from PDFs using PyPDFLoader or from eCFR API
SAMPLE_REGULATIONS = [
    Document(
        page_content="""
§ 395.3 Maximum driving time for property-carrying vehicles.

(a) Except as otherwise provided in this section, no motor carrier shall permit or require any driver used by it to drive a property-carrying commercial motor vehicle, and no such driver shall drive a property-carrying commercial motor vehicle:

(1) More than 11 cumulative hours following 10 consecutive hours off duty; or

(2) For any period after the end of the 14th hour after coming on duty following 10 consecutive hours off duty, even if the driver has not driven 11 hours.

(b) 60/70-hour limit. No motor carrier shall permit or require a driver of a property-carrying commercial motor vehicle to drive, nor shall any such driver drive:

(1) More than 60 hours in any period of 7 consecutive days if the employing motor carrier does not operate commercial motor vehicles every day of the week; or

(2) More than 70 hours in any period of 8 consecutive days if the employing motor carrier operates commercial motor vehicles every day of the week.

(c) Sleeper berth provision. A driver who uses a sleeper berth to satisfy the requirements of this part may accumulate the required 10 consecutive hours off duty by taking a combination of sleeper berth time and off-duty time, provided neither period is less than 2 hours.

FMCSA Fine Schedule: Violations of hours of service regulations carry fines up to $16,000 per violation per driver. Out-of-service orders may be issued immediately for egregious violations.
        """,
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
    ),
    Document(
        page_content="""
§ 382.301 Pre-employment testing.

(a) Prior to the first time a driver performs safety-sensitive functions for an employer, the driver shall undergo testing for controlled substances as a condition prior to being used, unless the requirements of paragraph (b) of this section are met.

(b) An employer is not required to administer a controlled substances test required by paragraph (a) of this section if:

(1) The driver has participated in a controlled substances testing program that meets the requirements of this part within the previous 30 days; and

(2) While participating in that program, either was tested for controlled substances within the past 6 months (from the date of application with the employer), or participated in the random controlled substances testing program for the previous 12 months (from the date of application with the employer); and

(3) The employer ensures that no prior employer of the driver of whom the employer has knowledge has records of a violation of this part or the controlled substances use rule of another DOT agency within the previous six months.

(c) Pre-employment alcohol testing. An employer may, but is not required to, conduct pre-employment alcohol testing under this part.

PENALTIES: Failure to conduct required pre-employment drug testing: up to $10,000 per violation. Using a driver who has not been tested: $10,000 per driver per day. Knowingly using a driver who tested positive: up to $25,000.
        """,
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
    ),
    Document(
        page_content="""
§ 396.17 Periodic inspection.

(a) Every motor carrier and intermodal equipment provider must systematically inspect, repair, and maintain, or cause to be systematically inspected, repaired, and maintained, all motor vehicles and intermodal equipment subject to its control.

(b) Parts and accessories shall be in safe and proper operating condition at all times. These include those listed in part 393 of this subchapter and any additional parts and accessories which may affect safety of operation, including but not limited to, frame and frame assemblies, suspension systems, axles and attaching parts, wheels and rims, and steering systems.

(c) Periodic inspection. Every commercial motor vehicle must be inspected at least once during each 12-month period in accordance with the minimum periodic inspection standards set forth in appendix G to this subchapter. Proof of inspection may be by a sticker affixed to the vehicle or by a report kept in the vehicle.

(d) Inspection record. The motor carrier or intermodal equipment provider must keep the original or a copy of the inspection report at the principal place of business of the motor carrier or intermodal equipment provider for a period of 14 months from the date of the inspection.

(e) A motor carrier operating a commercial motor vehicle that has not been periodically inspected as required by this section is subject to an out-of-service order.

FMCSA PENALTIES: Operating a vehicle without current inspection: $1,000-$10,000 per vehicle. Out-of-service vehicle on road: up to $16,000. Failure to maintain inspection records: $1,000-$10,000 per violation.
        """,
        metadata={
            "cfr_title": 49,
            "cfr_part": 396,
            "cfr_section": "396.17",
            "regulation_type": "vehicle_inspection",
            "severity": "serious",
            "max_fine_usd": 16000,
            "applies_to": "property_carrier",
            "effective_date": 2004,
            "source": "49 CFR Part 396",
            "short_title": "Periodic Vehicle Inspection — 12-Month Requirement",
        },
    ),
    Document(
        page_content="""
§ 391.11 General qualifications of drivers.

(a) A person shall not drive a commercial motor vehicle unless he/she is qualified to drive a commercial motor vehicle. Except as provided in § 391.63, a motor carrier shall not require or permit a person to drive a commercial motor vehicle unless that person is qualified to drive a commercial motor vehicle.

(b) Except as provided in subpart G of this part, a person is qualified to drive a motor vehicle if he/she:

(1) Is at least 21 years old;

(2) Can read and speak the English language sufficiently to converse with the general public, to understand highway traffic signs and signals in the English language, to respond to official inquiries, and to make entries on reports and records;

(3) Can, by reason of experience, training, or both, safely operate the type of commercial motor vehicle he/she drives;

(4) Is physically qualified to drive a commercial motor vehicle in accordance with subpart E of this part;

(5) Has a currently valid commercial motor vehicle operator's license issued only by one State or jurisdiction;

(6) Has prepared and furnished the motor carrier that employs him/her with the list of violations or the certificate as required by § 391.27;

(7) Is not disqualified to drive a commercial motor vehicle under the rules in § 391.15; and

(8) Has successfully completed a driver's road test and has been issued a certificate of driver's road test in accordance with § 391.31, or has presented an operator's license or a certificate of road test from a previous employer.

PENALTIES: Using an unqualified driver: up to $16,000 per violation. Failure to verify driver qualifications: $1,000-$10,000.
        """,
        metadata={
            "cfr_title": 49,
            "cfr_part": 391,
            "cfr_section": "391.11",
            "regulation_type": "driver_qualifications",
            "severity": "critical",
            "max_fine_usd": 16000,
            "applies_to": "employer",
            "effective_date": 1970,
            "source": "49 CFR Part 391",
            "short_title": "General Driver Qualification Requirements",
        },
    ),
    Document(
        page_content="""
§ 397.7 Parking.

(a) Unless emergency conditions make it necessary to do so, no person may park a cargo tank motor vehicle loaded with hazardous materials on or within 5 feet of the traveled portion of a public street or highway.

(b) Unless emergency conditions make it necessary to do so, no person may park a motor vehicle carrying Division 1.1, 1.2, or 1.3 (explosive) materials:

(1) On or within 5 feet of the traveled portion of a public street or highway;

(2) On private property (including premises of fueling or eating facility) without the knowledge and consent of the person who is responsible for the property and who is aware of the nature of the hazardous materials the vehicle is carrying; or

(3) Within 300 feet of a bridge, tunnel, dwelling, or place where people work, congregate, or assemble, except for brief periods when the necessities of operation require the vehicle to be parked and make it impracticable to park the vehicle in any other place.

§ 397.5 Attendance and surveillance of motor vehicles.

(a) A motor vehicle which contains Division 1.1, 1.2, or 1.3 materials must be attended at all times by its driver or a qualified representative of the motor carrier.

(b) A motor vehicle which contains a material listed as a poison inhalation hazard (PIH) in 49 CFR 172.100 must be attended by its driver or by a qualified representative of the motor carrier who is in the immediate vicinity of the vehicle and is aware of the nature of the hazardous materials the vehicle is carrying.

PENALTIES: Hazmat parking violations: $10,000-$50,000 per violation. Unattended explosive vehicle: $75,000+ and potential criminal charges.
        """,
        metadata={
            "cfr_title": 49,
            "cfr_part": 397,
            "cfr_section": "397.7",
            "regulation_type": "hazmat",
            "severity": "critical",
            "max_fine_usd": 75000,
            "applies_to": "hazmat_carrier",
            "effective_date": 1977,
            "source": "49 CFR Part 397",
            "short_title": "Hazardous Materials — Parking and Attendance Requirements",
        },
    ),
]


def init_pinecone_index(pc: Pinecone) -> None:
    """Create Pinecone index if it doesn't exist."""
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        print(f"[Pinecone] Creating index: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"[Pinecone] Index '{PINECONE_INDEX_NAME}' already exists.")


def ingest(use_sample_data: bool = True, data_dir: str = "data/sample_regulations") -> PineconeVectorStore:
    """
    Main ingestion pipeline.
    
    Args:
        use_sample_data: If True, uses built-in sample regulations (no files needed).
        data_dir: Directory containing .txt regulation files (if use_sample_data=False).
    
    Returns:
        Configured PineconeVectorStore ready for retrieval.
    """
    print("\n" + "="*60)
    print("  FMCSA Regulatory Compliance RAG — Ingestion Pipeline")
    print("="*60 + "\n")

    # 1. Load documents
    if use_sample_data:
        raw_docs = SAMPLE_REGULATIONS
        print(f"[Loader] Using {len(raw_docs)} built-in sample regulations")
    else:
        raw_docs = load_regulation_documents(data_dir)

    # 2. Parent-child chunking
    strategy = RegulatoryChunkingStrategy()
    parent_docs, child_docs = strategy.create_parent_child_pairs(raw_docs)

    # 3. Embeddings
    embeddings = get_embeddings()

    # 4. Pinecone init
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY not found in environment")
    pc = Pinecone(api_key=api_key)
    init_pinecone_index(pc)

    # 5. Embed & upsert child chunks (these are what get retrieved)
    print(f"\n[Pinecone] Upserting {len(child_docs)} child chunks...")
    vectorstore = PineconeVectorStore.from_documents(
        documents=child_docs,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE,
    )
    print(f"[Pinecone] ✅ Ingestion complete. {len(child_docs)} chunks indexed.")
    print(f"\nIndex: {PINECONE_INDEX_NAME} | Namespace: {PINECONE_NAMESPACE}\n")
    return vectorstore


if __name__ == "__main__":
    ingest(use_sample_data=True)
