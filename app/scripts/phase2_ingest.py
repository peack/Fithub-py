# app/scripts/phase2_ingest.py
import json
import os
from pathlib import Path

import fitz
from dotenv import load_dotenv
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
PHASE1_PATH = PROJECT_DIR / "output" / "phase1_classifications.json"

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Supabase ──────────────────────────────────────────────────────────────────
client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))


# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_full_text(pdf_path: str) -> tuple[str, int]:
    """Extract full text and char count from PDF."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip(), len(text)
    except Exception as e:
        return f"EXTRACTION_ERROR: {e}", 0


def get_processed_filepaths() -> set:
    """Fetch already-inserted filepaths from DB to allow resume."""
    result = client.table("fithub_documents").select("filepath").execute()
    return {row["filepath"] for row in result.data}


def get_page_count(pdf_path: str) -> int:
    try:
        doc = fitz.open(pdf_path)
        count = doc.page_count
        doc.close()
        return count
    except:
        return 0


def get_size_mb(pdf_path: str) -> float:
    try:
        return round(Path(pdf_path).stat().st_size / (1024 * 1024), 2)
    except:
        return 0.0


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    with open(PHASE1_PATH, "r", encoding="utf-8") as f:
        phase1 = json.load(f)

    # Filter out image-based and errored docs
    docs = [d for d in phase1 if d.get("status") == "ok"]
    print(f"Phase 1 docs eligible : {len(docs)}")

    already_done = get_processed_filepaths()
    print(f"Already in DB         : {len(already_done)}")
    print(f"To process            : {len(docs) - len(already_done)}\n")

    ok = 0
    skipped = 0
    errors = []

    for i, doc in enumerate(docs, 1):
        filepath = doc["file"]

        if filepath in already_done:
            print(f"[{i}/{len(docs)}] SKIP  {Path(filepath).name}")
            skipped += 1
            continue

        print(f"[{i}/{len(docs)}] Processing: {Path(filepath).name}")

        # Extract text
        full_text, char_count = extract_full_text(filepath)

        if full_text.startswith("EXTRACTION_ERROR"):
            print(f"         → extraction error, skipping")
            errors.append({"file": filepath, "error": full_text})
            continue

        # Insert into fithub_documents
        doc_row = {
            "filename": Path(filepath).name,
            "filepath": filepath,
            "folder": doc.get("folder"),
            "page_count": get_page_count(filepath),
            "size_mb": get_size_mb(filepath),
            "detected_type": doc.get("doc_type"),
            "structure_notes": doc.get("structure_notes"),
            "confidence": doc.get("confidence"),
            "status": "ingested",
        }

        try:
            result = client.table("fithub_documents").insert(doc_row).execute()
            document_id = result.data[0]["id"]

            # Insert into fithub_raw_text
            client.table("fithub_raw_text").insert(
                {
                    "document_id": document_id,
                    "full_text": full_text,
                    "char_count": char_count,
                }
            ).execute()

            print(f"         → inserted ({char_count:,} chars)")
            ok += 1

        except Exception as e:
            print(f"         → DB error: {e}")
            errors.append({"file": filepath, "error": str(e)})

    print(f"\nDone. inserted={ok}, skipped={skipped}, errors={len(errors)}")
    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")


if __name__ == "__main__":
    main()
