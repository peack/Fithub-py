# app/scripts/phase5_chunk.py
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
LOG_DIR = PROJECT_DIR / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Config ────────────────────────────────────────────────────────────────────
EMB_MODEL = "bge-m3-Q8_0.gguf"
EMB_BASE = "http://localhost:8082/v1"
CHUNK_SIZE = 512  # target chars per chunk
OVERLAP = 50  # overlap chars between chunks
EMB_BATCH = 32  # embeddings per API call
TARGET_TYPES = ["workout_program", "nutrition_guide"]
SKIP_PREAMBLE = 2000

# Headings to skip — low value content
SKIP_HEADINGS = {
    "introduction",
    "legal & medical disclaimer",
    "disclaimer",
    "community engagement",
    "about the author",
    "copyright",
    "table of contents",
    "welcome",
    "foreword",
    "preface",
    "terms and conditions",
    "medical disclaimer",
}

BOILERPLATE_PATTERNS = [
    r"copyright",
    r"all rights reserved",
    r"without written consent",
    r"no portion.*may be",
    r"medical disclaimer",
    r"consult.*physician",
    r"eBook may b",
    r"please do not post",
]

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"phase5_chunk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
emb = OpenAI(api_key="no-key", base_url=EMB_BASE)


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_docs() -> list:
    result = (
        db.table("fithub_documents")
        .select("id, filename, detected_type")
        .in_("detected_type", TARGET_TYPES)
        .execute()
    )
    return result.data


def is_quality_chunk(chunk: str) -> bool:
    chunk_lower = chunk.lower()
    # Skip if too short
    if len(chunk) < 100:
        return False
    # Skip boilerplate
    for pattern in BOILERPLATE_PATTERNS:
        if re.search(pattern, chunk_lower):
            return False
    return True


def get_already_chunked() -> set:
    result = db.table("fithub_chunks").select("document_id").execute()
    return {r["document_id"] for r in result.data}


def get_raw_text(document_id: str) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    return result.data.get("full_text", "") if result.data else ""


def get_sections(document_id: str) -> list:
    result = (
        db.table("fithub_sections")
        .select("heading, block_type, sequence_order")
        .eq("document_id", document_id)
        .not_.is_("heading", "null")
        .order("sequence_order")
        .execute()
    )
    return result.data


def should_skip_heading(heading: str) -> bool:
    return heading.lower().strip() in SKIP_HEADINGS


def fixed_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed size chunks with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if len(c) > 50]  # skip tiny chunks


def get_body_text(text: str) -> str:
    """Skip preamble boilerplate."""
    return text[SKIP_PREAMBLE:] if len(text) > SKIP_PREAMBLE else text


def heading_chunks(
    text: str, headings: list, chunk_size: int, overlap: int
) -> list[str]:
    """Split text on detected headings, fallback to fixed chunks per section."""
    chunks = []
    positions = []

    # Find heading positions in raw text
    for section in headings:
        heading = section["heading"]
        if should_skip_heading(heading):
            continue

        # Search for heading in text (case insensitive, partial match)
        pattern = re.escape(heading[:30])  # use first 30 chars for matching
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            positions.append(match.start())

    positions = sorted(set(positions))

    if not positions:
        # No headings found — fall back to fixed chunking
        return fixed_chunks(text, chunk_size, overlap)

    # Add start and end boundaries
    boundaries = [0] + positions + [len(text)]

    for i in range(len(boundaries) - 1):
        section_text = text[boundaries[i] : boundaries[i + 1]].strip()
        if len(section_text) < 50:
            continue
        if len(section_text) <= chunk_size * 2:
            # Section fits in 1-2 chunks — keep as is
            chunks.append(section_text)
        else:
            # Section too long — sub-chunk it
            chunks.extend(fixed_chunks(section_text, chunk_size, overlap))

    return chunks


def get_embeddings(texts: list[str]) -> list[list[float]]:
    response = emb.embeddings.create(model=EMB_MODEL, input=texts)
    return [r.embedding for r in response.data]


def format_vector(v: list[float]) -> str:
    return "[" + ",".join(str(x) for x in v) + "]"


def save_chunks(document_id: str, chunks: list[str], vectors: list):
    """Save chunks and embeddings in batches."""
    rows = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        rows.append(
            {
                "document_id": document_id,
                "chunk_index": i,
                "content": chunk,
                "embedding": format_vector(vector),
            }
        )

    # Insert in batches of 50
    for i in range(0, len(rows), 50):
        batch = rows[i : i + 50]
        db.table("fithub_chunks").insert(batch).execute()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("Phase 5 — Chunking & Embedding")
    log.info(f"Chunk size : {CHUNK_SIZE} chars")
    log.info(f"Overlap    : {OVERLAP} chars")
    log.info(f"EMB model  : {EMB_MODEL}")
    log.info("=" * 60)

    docs = get_docs()
    already_done = get_already_chunked()
    to_process = [d for d in docs if d["id"] not in already_done]

    log.info(f"Total docs     : {len(docs)}")
    log.info(f"Already chunked: {len(already_done)}")
    log.info(f"To process     : {len(to_process)}\n")

    ok = skipped = errors = 0
    total_chunks = 0

    for i, doc in enumerate(tqdm(to_process, desc="Chunking docs", unit="doc"), 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        doc_type = doc["detected_type"]

        try:
            # Get raw text
            text = get_raw_text(doc_id)
            text = get_body_text(text)  # skip preamble boilerplate

            if not text:
                log.warning(f"[{i}] No text: {filename}")
                skipped += 1
                continue

            # Get sections for workout docs
            if doc_type == "workout_program":
                sections = get_sections(doc_id)
                chunks = heading_chunks(text, sections, CHUNK_SIZE, OVERLAP)
            else:
                chunks = fixed_chunks(text, CHUNK_SIZE, OVERLAP)

            if not chunks:
                log.warning(f"[{i}] No chunks produced: {filename}")
                skipped += 1
                continue

            chunks = [c for c in chunks if is_quality_chunk(c)]

            # Embed in batches
            all_vectors = []
            for j in range(0, len(chunks), EMB_BATCH):
                batch = chunks[j : j + EMB_BATCH]
                vectors = get_embeddings(batch)
                all_vectors.extend(vectors)

            if i == 1:
                log.info(f"\nSample chunks from {filename}:")
                for j, chunk in enumerate(chunks[:3]):
                    log.info(f"\n  Chunk {j}:")
                    log.info(f"  Length: {len(chunk)} chars")
                    log.info(f"  Preview: {chunk[:150]}")

            # Save to DB
            save_chunks(doc_id, chunks, all_vectors)

            total_chunks += len(chunks)
            log.info(
                f"[{i}/{len(to_process)}] {filename[:50]:50s} → {len(chunks)} chunks"
            )
            ok += 1

        except Exception as e:
            log.error(f"[{i}] Error {filename}: {e}")
            errors += 1

    log.info(f"\n{'=' * 60}")
    log.info(f"Done. ok={ok}, skipped={skipped}, errors={errors}")
    log.info(f"Total chunks created: {total_chunks}")
    log.info(f"Log: {log_file}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
