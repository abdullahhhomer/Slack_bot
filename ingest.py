"""Chroma vector store: collections, chunking and ingestion.

Past proposals are split by section heading. Each chunk is one section, tagged with
source, industry and a normalised section_type so searches can be filtered.
"""
import logging
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

log = logging.getLogger(__name__)

CHROMA_PATH = "chroma"
PROPOSALS_DIR = Path("data/proposals")

# One local CPU embedding model (all-MiniLM-L6-v2 via ONNX) shared by every collection.
EMBEDDING_FUNCTION = DefaultEmbeddingFunction()

# Normalise free-form proposal headings to a fixed set of section types.
# Checked in order, first match wins, e.g. "TIMELINE AND COST" -> timeline.
SECTION_KEYWORDS = [
    ("executive_summary", ["EXECUTIVE SUMMARY", "OVERVIEW"]),
    ("problem", ["PROBLEM", "CHALLENGE"]),
    ("timeline", ["TIMELINE"]),
    ("budget", ["BUDGET", "COST", "PRICING"]),
    ("next_steps", ["NEXT STEPS"]),
    ("solution", ["SOLUTION", "WHAT WE WILL BUILD", "TECHNICAL", "INTEGRATION", "DELIVERABLE"]),
    ("about", ["ABOUT"]),
]
SECTION_TYPES = [section_type for section_type, _ in SECTION_KEYWORDS] + ["other"]

_client = chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))


def get_collection(name: str):
    """Get (or create) a collection that uses cosine distance and the shared embedding model."""
    return _client.get_or_create_collection(
        name,
        embedding_function=EMBEDDING_FUNCTION,
        configuration={"hnsw": {"space": "cosine"}},
    )


def normalise_section_type(heading: str) -> str:
    heading = heading.upper()
    for section_type, keywords in SECTION_KEYWORDS:
        if any(keyword in heading for keyword in keywords):
            return section_type
    return "other"


def industry_from_filename(path: Path) -> str:
    """proposal_retail2.txt -> retail"""
    name = path.stem.removeprefix("proposal_")
    return re.sub(r"\d+$", "", name)


def chunk_proposal(text: str) -> list[dict]:
    """Split a proposal into sections.

    The files separate sections with a line containing only '---'. The first block is
    the cover (title, client, date); every later block starts with an ALL-CAPS heading.
    A block without a heading (e.g. "Note: ...") is a footnote to the section before it,
    so it is merged into that section instead of becoming its own chunk.
    """
    blocks = [b.strip() for b in re.split(r"^---$", text, flags=re.MULTILINE) if b.strip()]
    chunks = []
    for i, block in enumerate(blocks):
        heading = block.splitlines()[0].strip()
        if i == 0:
            section_type = "about"  # cover block: proposal title, client name, date
        elif heading.isupper():
            section_type = normalise_section_type(heading)
        else:
            chunks[-1]["text"] += "\n\n" + block
            continue
        # Keep the heading in the chunk text so the embedding knows what the section is about.
        chunks.append({"heading": heading, "section_type": section_type, "text": block})
    return chunks


def ingest_proposals() -> None:
    """Add every proposal file to the 'proposals' collection, skipping files already ingested."""
    collection = get_collection("proposals")
    for path in sorted(PROPOSALS_DIR.glob("*.txt")):
        if collection.get(where={"source": path.name}, limit=1)["ids"]:
            continue  # already ingested on a previous startup

        chunks = chunk_proposal(path.read_text(encoding="utf-8"))
        industry = industry_from_filename(path)
        collection.add(
            ids=[f"{path.name}::{i}" for i in range(len(chunks))],
            documents=[c["text"] for c in chunks],
            metadatas=[
                {
                    "source": path.name,
                    "industry": industry,
                    "section_type": c["section_type"],
                    "heading": c["heading"],
                }
                for c in chunks
            ],
        )
        log.info("Ingested %s: %d sections (industry=%s)", path.name, len(chunks), industry)
    log.info("Proposals collection has %d chunks", collection.count())


def build_where(**filters) -> dict | None:
    """Turn keyword filters into a Chroma 'where' clause, ignoring None values."""
    conditions = [{key: value} for key, value in filters.items() if value]
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_proposals(query: str, industry: str | None = None,
                     section_type: str | None = None, k: int = 4) -> list[dict]:
    """Semantic search over past proposal sections, optionally filtered by metadata."""
    result = get_collection("proposals").query(
        query_texts=[query],
        n_results=k,
        where=build_where(industry=industry, section_type=section_type),
    )
    return [
        {"id": chunk_id, "text": doc, "distance": round(dist, 3), **meta}
        for chunk_id, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def list_industries() -> list[str]:
    """The industry values present in the proposals collection (valid filter values)."""
    metadatas = get_collection("proposals").get(include=["metadatas"])["metadatas"]
    return sorted({m["industry"] for m in metadatas})


# --- Transcripts -------------------------------------------------------------------

TRANSCRIPT_CHUNK_SIZE = 1500  # characters
TRANSCRIPT_OVERLAP = 300      # characters of whole turns repeated at the start of the next chunk


def chunk_transcript(text: str) -> list[str]:
    """Split a transcript into chunks of whole speaker turns.

    A turn is one paragraph ("Marcus: ..."), so no one is cut off mid-sentence. Turns are
    packed into chunks of up to ~1500 chars. Each new chunk starts with the last turns of
    the previous chunk (up to ~300 chars), so a question and its answer are not split apart.
    A single turn longer than the chunk size becomes a chunk on its own.
    """
    turns = [t.strip() for t in re.split(r"\n\s*\n", text) if t.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for turn in turns:
        if current and len("\n\n".join(current + [turn])) > TRANSCRIPT_CHUNK_SIZE:
            chunks.append("\n\n".join(current))
            # Overlap: carry over whole turns from the end, up to TRANSCRIPT_OVERLAP chars.
            overlap: list[str] = []
            for previous in reversed(current):
                if len("\n\n".join([previous] + overlap)) > TRANSCRIPT_OVERLAP:
                    break
                overlap.insert(0, previous)
            current = overlap
        current.append(turn)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def add_transcript(session_id: str, upload_id: int, filename: str, text: str) -> int:
    """Index one uploaded transcript for semantic search within its session. Returns the chunk count."""
    chunks = chunk_transcript(text)
    get_collection("transcripts").add(
        ids=[f"{session_id}::{upload_id}::{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"session_id": session_id, "upload_id": upload_id, "filename": filename} for _ in chunks],
    )
    log.info("Indexed %s for %s: %d transcript chunks", filename, session_id, len(chunks))
    return len(chunks)


def search_transcript(session_id: str, query: str, k: int = 3) -> list[dict]:
    """Semantic search over one session's transcripts only (metadata filter on session_id)."""
    result = get_collection("transcripts").query(
        query_texts=[query], n_results=k, where={"session_id": session_id},
    )
    return [
        {"text": doc, "distance": round(dist, 3), **meta}
        for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]
