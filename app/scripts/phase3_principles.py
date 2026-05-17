# app/scripts/phase3_principles.py
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
LOG_DIR = PROJECT_DIR / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Config ────────────────────────────────────────────────────────────────────
TEST_MODE = False  # ← set False to write to DB
TEST_LIMIT = 5  # ← docs to process in test mode
BATCH_START = 1  # ← start from this doc index (1-based)
BATCH_END = None  # ← end at this doc index, None = all
TEXT_LIMIT = 8000  # ← chars to sample per doc
MODEL = os.getenv("SMALL_GEMMA_MODEL")
API_BASE = "http://localhost:8081/v1"
MAX_TOKENS = 2000

TARGET_TYPES = ["workout_program", "nutrition_guide"]

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"phase3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
llm = OpenAI(api_key="no-key", base_url=API_BASE)


# ── Sampling ──────────────────────────────────────────────────────────────────
def smart_sample(text: str) -> str:
    if len(text) <= TEXT_LIMIT:
        return text
    body = text[2000:]
    body_len = len(body)
    third = body_len // 3
    early = body[:2000]
    middle = body[third - 2000 : third + 2000]
    end = body[-2000:]
    return f"{early}\n[...]\n{middle}\n[...]\n{end}"


# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = "You are a fitness knowledge extractor. Respond only with valid JSON. No markdown, no preamble."


def build_prompt(text: str, doc_type: str) -> str:
    return f"""Extract principles and insights from this {doc_type} document.

Document text:
---
{text}
---

Rules for principles:
- Maximum 10 principles
- Must be explicitly stated in document, never inferred
- Must contain specific actionable or factual guidance
- No vague motivation, no legal/disclaimer content
- category: one of [strength, hypertrophy, fat_loss, nutrition, recovery, mindset, programming, supplementation]
- actionable: true if reader can DO something specific, false if inspirational/conceptual
- confidence: "explicit" if directly stated, "implicit" if strongly implied

Rules for insights:
- Maximum 5 insights
- Psychological, mindset, or experiential guidance
- Something a good coach would say to a client
- Not generic motivation or empty affirmation
- insight_type: one of [mindset, visualization, adherence, self_talk, progress, lifestyle, community, identity, intuition]
- actionable: true if reader can DO something specific, false if inspirational/conceptual
- confidence: "explicit" if directly stated, "implicit" if strongly implied

Return ONLY this JSON:
{{
  "principles": [
    {{
      "text": "principle statement",
      "category": "",
      "actionable": true,
      "confidence": "explicit|implicit"
    }}
  ],
  "insights": [
    {{
      "text": "insight statement",
      "insight_type": "",
      "actionable": true,
      "confidence": "explicit|implicit"
    }}
  ]
}}"""


# ── LLM ───────────────────────────────────────────────────────────────────────
def extract(text: str, doc_type: str) -> dict:
    try:
        response = llm.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(text, doc_type)},
            ],
            temperature=0.1,
            max_tokens=MAX_TOKENS,
        )
        raw = response.choices[0].message.content.strip()

        if "<think>" in raw:
            raw = raw.split("</think>")[-1].strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip().rstrip("```").strip()

        return {"status": "ok", **json.loads(raw)}

    except json.JSONDecodeError as e:
        return {"status": "parse_error", "error": str(e)}
    except Exception as e:
        return {"status": "api_error", "error": str(e)}


# ── DB Writes ─────────────────────────────────────────────────────────────────
def get_processed_ids() -> set:
    result = db.table("fithub_principles").select("source_document").execute()
    return {r["source_document"] for r in result.data}


def write_principles(doc_id: str, principles: list):
    for p in principles:
        db.table("fithub_principles").insert(
            {
                "text": p.get("text"),
                "category": p.get("category"),
                "actionable": p.get("actionable", True),
                "confidence": p.get("confidence", "implicit"),
                "source_document": doc_id,
                "frequency_count": 1,
            }
        ).execute()


def write_insights(doc_id: str, insights: list):
    for i in insights:
        db.table("fithub_insights").insert(
            {
                "text": i.get("text"),
                "insight_type": i.get("insight_type"),
                "actionable": i.get("actionable", True),
                "confidence": i.get("confidence", "implicit"),
                "source_document": doc_id,
            }
        ).execute()


def get_raw_text(document_id: str) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    return result.data.get("full_text", "") if result.data else ""


def get_docs() -> list:
    result = (
        db.table("fithub_documents")
        .select("id, filename, detected_type")
        .in_("detected_type", TARGET_TYPES)
        .neq("status", "pending")
        .execute()
    )
    return result.data


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info(f"Phase 3 — Principle & Insight Extraction")
    log.info(f"TEST_MODE  : {TEST_MODE}")
    log.info(f"BATCH      : {BATCH_START} → {BATCH_END or 'end'}")
    log.info(f"MODEL      : {MODEL}")
    log.info("=" * 60)

    all_docs = get_docs()
    processed = get_processed_ids()

    # Apply batch slice (1-based)
    start = BATCH_START - 1
    end = BATCH_END if BATCH_END else len(all_docs)
    docs = all_docs[start:end]

    # Filter already processed
    docs = [d for d in docs if d["id"] not in processed]

    # Apply test limit
    if TEST_MODE:
        docs = docs[:TEST_LIMIT]
        log.info(f"TEST MODE — processing {len(docs)} docs, no DB writes\n")
    else:
        log.info(f"Docs to process: {len(docs)}\n")

    ok = skipped = errors = 0
    error_log = []

    for i, doc in enumerate(docs, 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        doc_type = doc["detected_type"]

        log.info(f"[{i}/{len(docs)}] {filename}  ({doc_type})")

        # Get text
        text = get_raw_text(doc_id)
        if not text:
            log.warning(f"  → no raw text, skipping")
            error_log.append({"file": filename, "error": "no raw text"})
            skipped += 1
            continue

        sample = smart_sample(text)
        result = extract(sample, doc_type)

        if result["status"] != "ok":
            msg = f"{result['status']}: {result.get('error', '')}"
            log.error(f"  → {msg}")
            error_log.append({"file": filename, "error": msg})
            errors += 1
            continue

        principles = result.get("principles", [])
        insights = result.get("insights", [])

        log.info(f"  → {len(principles)} principles, {len(insights)} insights")

        # Log sample output
        for p in principles[:3]:
            log.info(
                f"     P [{p.get('category'):15s}] [{('✓' if p.get('actionable') else '○')}] {p.get('text', '')[:80]}"
            )
        for ins in insights[:2]:
            log.info(
                f"     I [{ins.get('insight_type'):15s}] [{('✓' if ins.get('actionable') else '○')}] {ins.get('text', '')[:80]}"
            )

        if not TEST_MODE:
            try:
                write_principles(doc_id, principles)
                write_insights(doc_id, insights)
                ok += 1
            except Exception as e:
                msg = f"DB write error: {e}"
                log.error(f"  → {msg}")
                error_log.append({"file": filename, "error": msg})
                errors += 1
        else:
            ok += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info(f"Done. ok={ok}, skipped={skipped}, errors={errors}")
    if TEST_MODE:
        log.info("TEST MODE — no data written to DB")
    log.info(f"Log: {log_file}")

    if error_log:
        err_path = (
            LOG_DIR / f"phase3_errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump(error_log, f, indent=2)
        log.info(f"Errors: {err_path}")

    log.info("=" * 60)


if __name__ == "__main__":
    main()
