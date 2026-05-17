# app/scripts/phase2b_nutrition.py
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

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = (
    LOG_DIR / f"nutrition_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),  # also print to terminal
    ],
)
log = logging.getLogger(__name__)

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
llm = OpenAI(api_key="no-key", base_url="http://localhost:8081/v1")
MODEL = "google_gemma-3-4b-it-Q4_K_M.gguf"
MAX_TOKENS = 800
TEXT_LIMIT = 6000

# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = "You are a nutrition document tagger. Respond only with valid JSON. No markdown, no preamble."


def build_prompt(text: str) -> str:
    return f"""Analyze this nutrition document and extract tags.

Document text:
---
{text}
---

Return ONLY this JSON structure:
{{
  "goal": [],
  "level": [],
  "diet_type": [],
  "gender_focus": "",
  "duration_weeks": null,
  "meal_frequency": null,
  "has_meal_plans": false,
  "has_recipes": false,
  "has_macro_targets": false,
  "has_grocery_lists": false,
  "has_supplements": false,
  "has_food_swaps": false,
  "has_workout_component": false
}}

Rules:
- goal: ONLY use exact values from [fat_loss, muscle_gain, performance, health, recomposition]
  Map similar concepts: "weight loss" → fat_loss, "tone up" → fat_loss,
  "build muscle" → muscle_gain, "gut health" → health
  Never invent new goal values outside this list

- level: any of [beginner, intermediate, advanced, all]
- diet_type: any of [vegan, vegetarian, keto, paleo, flexible, mediterranean, carnivore]
- gender_focus: one of [neutral, male, female]
- duration_weeks: integer if explicitly stated, else null
- meal_frequency: meals per day if stated, else null
- boolean flags: true only if explicitly present in document
- 5 words max per any string field"""


# ── DB Helpers ────────────────────────────────────────────────────────────────
def get_pending_docs() -> list:
    """Get nutrition docs that need extraction, skip 'skip' tier."""
    result = (
        db.table("fithub_documents")
        .select("id, filename, extraction_tier")
        .eq("detected_type", "nutrition_guide")
        .eq("status", "ingested")
        .execute()
    )

    docs = result.data
    # Filter out skip tier
    eligible = [d for d in docs if d.get("extraction_tier") != "skip"]
    skipped = [d for d in docs if d.get("extraction_tier") == "skip"]

    log.info(
        f"Found {len(docs)} nutrition docs — {len(eligible)} eligible, {len(skipped)} skipped (tier=skip)"
    )
    return eligible


def get_already_processed() -> set:
    result = db.table("fithub_nutrition_tags").select("document_id").execute()
    return {r["document_id"] for r in result.data}


def get_raw_text(document_id: str) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    if not result.data:
        return ""
    full = result.data.get("full_text", "")
    return smart_sample(full)


def write_tags(document_id: str, tags: dict):
    db.table("fithub_nutrition_tags").insert(
        {
            "document_id": document_id,
            "goal": tags.get("goal", []),
            "level": tags.get("level", []),
            "diet_type": tags.get("diet_type", []),
            "gender_focus": tags.get("gender_focus", "neutral"),
            "duration_weeks": tags.get("duration_weeks"),
            "meal_frequency": tags.get("meal_frequency"),
            "has_meal_plans": tags.get("has_meal_plans", False),
            "has_recipes": tags.get("has_recipes", False),
            "has_macro_targets": tags.get("has_macro_targets", False),
            "has_grocery_lists": tags.get("has_grocery_lists", False),
            "has_supplements": tags.get("has_supplements", False),
            "has_food_swaps": tags.get("has_food_swaps", False),
            "has_workout_component": tags.get("has_workout_component", False),
        }
    ).execute()


def update_doc_status(document_id: str):
    db.table("fithub_documents").update({"status": "structured"}).eq(
        "id", document_id
    ).execute()


# ── LLM ───────────────────────────────────────────────────────────────────────
def extract_tags(text: str) -> dict:
    try:
        response = llm.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(text)},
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
        return {"status": "parse_error", "error": str(e), "raw": raw[:200]}
    except Exception as e:
        return {"status": "api_error", "error": str(e)}


def smart_sample(text: str) -> str:
    """Sample from across document rather than just start."""
    if len(text) < 8000:
        return text  # short doc, use all of it

    body = text[2000:]  # skip preamble
    body_len = len(body)
    third = body_len // 3

    early = body[:2000]
    middle = body[third - 1000 : third + 1000]
    end = body[-1000:]

    return f"{early}\n[...]\n{middle}\n[...]\n{end}"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("Phase 2b — Nutrition Tag Extraction")
    log.info("=" * 60)

    docs = get_pending_docs()
    already_done = get_already_processed()

    to_process = [d for d in docs if d["id"] not in already_done]
    log.info(f"Already processed : {len(already_done)}")
    log.info(f"To process        : {len(to_process)}")
    log.info("")

    ok = skipped = errors = 0
    error_log = []

    for i, doc in enumerate(to_process, 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        tier = doc.get("extraction_tier", "unknown")

        log.info(f"[{i}/{len(to_process)}] {filename}  (tier={tier})")

        # Pull text
        text = get_raw_text(doc_id)
        if not text:
            log.warning(f"  → no raw text found, skipping")
            error_log.append({"file": filename, "error": "no raw text"})
            skipped += 1
            continue

        # Extract
        result = extract_tags(text)

        if result["status"] != "ok":
            msg = f"{result['status']}: {result.get('error', '')}"
            log.error(f"  → {msg}")
            error_log.append({"file": filename, "error": msg})
            errors += 1
            continue

        # Write to DB
        try:
            write_tags(doc_id, result)
            update_doc_status(doc_id)

            flags = [k for k in result if k.startswith("has_") and result[k]]
            log.info(
                f"  → ok | goal={result.get('goal')} diet={result.get('diet_type')} flags={flags}"
            )
            ok += 1

        except Exception as e:
            msg = f"DB write error: {e}"
            log.error(f"  → {msg}")
            error_log.append({"file": filename, "error": msg})
            errors += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info(f"Done. ok={ok}, skipped={skipped}, errors={errors}")
    log.info(f"Log saved to: {log_file}")

    if error_log:
        err_path = (
            LOG_DIR
            / f"nutrition_errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump(error_log, f, indent=2)
        log.info(f"Error details: {err_path}")

    log.info("=" * 60)


if __name__ == "__main__":
    main()
