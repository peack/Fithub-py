# app/scripts/phase2b_extract.py
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
llm = OpenAI(api_key="no-key", base_url="http://localhost:8081/v1")
# MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"  # big model on 8080
# MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"
MODEL = "google_gemma-3-4b-it-Q4_K_M.gguf"
TEXT_LIMIT = 6000
MAX_TOKENS = 2000

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a fitness document analyzer.
Extract structured metadata as JSON only.
No explanation, no markdown, no preamble.
Only extract what explicitly exists in the document."""


def build_prompt(doc_type: str, text: str) -> str:
    base = f"""Document type: {doc_type}

Document text:
---
{text}
---

Return exactly this JSON structure:
{{
  "tags": {{
    "goal": [],
    "level": [],
    "equipment": [],
    "gender_focus": "",
    "duration_weeks": null,
    "sessions_per_week": null,
    "days_per_week": null
  }},
  "blocks": [
    {{
      "block_type": "",
      "title": "",
      "has_variables": false,
      "content_summary": "",
      "split_type": ""
    }}
  ],
  "has_renderable_content": true
}}"""

    instructions = {
        "workout_program": """
Focus on detecting:
- goal: any of [strength, hypertrophy, fat_loss, endurance, athletic, general_fitness]
- level: any of [beginner, intermediate, advanced, all]
- equipment: any of [barbell, dumbbells, cables, machines, bodyweight, kettlebells, bands, rings]
- gender_focus: one of [neutral, male, female]
- duration_weeks: integer if stated, else null
- sessions_per_week: integer if stated, else null
- days_per_week: integer if stated, else null
- block_type: one of [schedule, variable_table, step_list, progress_marker, tip_list, swap_list, info_card, introduction]
- split_type per block: one of [full_body, upper_lower, ppl, bro_split, arnold, conjugate, circuit, hiit, emom, amrap, athletic, custom, unknown]
- has_variables: true if block contains sets/reps/weight/rest/tempo values
- Maximum 8 blocks, most important and unique sections only
- Skip redundant or near-identical sections
- content_summary: 5 words max""",
    }

    return base + instructions.get(doc_type, instructions["workout_program"])


# ── LLM Call ──────────────────────────────────────────────────────────────────
def extract_structure(doc_type: str, text: str) -> dict:
    try:
        response = llm.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(doc_type, text)},
            ],
            temperature=0.1,
            max_tokens=MAX_TOKENS,
        )
        raw = response.choices[0].message.content.strip()
        print(f"DEBUG raw response:\n{raw}\n---")
        # print(f"DEBUG token count: {len(raw.split())}")
        # print(f"DEBUG last 200 chars: {raw[-200:]}")

        # Clean up just in case
        if "<think>" in raw:
            raw = raw.split("</think>")[-1].strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip().rstrip("```").strip()

        return {"status": "ok", **json.loads(raw)}

    except json.JSONDecodeError:
        return {"status": "parse_error", "raw": raw}
    except Exception as e:
        return {"status": "api_error", "error": str(e)}


# ── DB Writes ─────────────────────────────────────────────────────────────────
def write_tags(document_id: str, tags: dict):
    db.table("fithub_workout_tags").insert(
        {
            "document_id": document_id,
            "goal": tags.get("goal", []),
            "level": [tags["level"]]
            if isinstance(tags.get("level"), str)
            else tags.get("level", []),
            "equipment": tags.get("equipment", []),
            "gender_focus": tags.get("gender_focus", "neutral"),
            "duration_weeks": tags.get("duration_weeks"),
            "sessions_per_week": tags.get("sessions_per_week"),
            "days_per_week": tags.get("days_per_week"),
        }
    ).execute()


def write_blocks(document_id: str, blocks: list):
    for i, block in enumerate(blocks):
        db.table("fithub_sections").insert(
            {
                "document_id": document_id,
                "section_type": "block",
                "block_type": block.get("block_type"),
                "heading": block.get("title"),
                "has_variables": block.get("has_variables", False),
                "content_summary": block.get("content_summary"),
                "split_type": block.get("split_type"),
                "sequence_order": i,
                "raw_content": None,
                "structured_data": None,
            }
        ).execute()


def update_doc_status(document_id: str, has_renderable: bool):
    db.table("fithub_documents").update({"status": "structured"}).eq(
        "id", document_id
    ).execute()


# ── Main ──────────────────────────────────────────────────────────────────────
def get_pending_docs():
    result = (
        db.table("fithub_documents")
        .select("id, filename, detected_type")
        .eq("status", "ingested")
        .eq("detected_type", "workout_program")
        .execute()
    )
    return result.data


def get_test_docs():
    results = []
    for doc_type in ["workout_program", "nutrition_guide", "recipe_book"]:
        result = (
            db.table("fithub_documents")
            .select("id, filename, detected_type")
            .eq("detected_type", doc_type)
            .eq("status", "ingested")
            .limit(1)
            .execute()
        )
        if result.data:
            results.extend(result.data)
    return results


def get_raw_text(document_id: str) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    return result.data["full_text"][: TEXT_LIMIT * 6] if result.data else ""


def main():
    # Filter to supported types
    supported = {"workout_program", "nutrition_guide", "recipe_book"}
    docs = get_pending_docs()
    # docs = [d for d in get_pending_docs() if d["detected_type"] in supported]
    print(f"Docs to structure: {len(docs)}\n")

    ok = skipped = errors = 0

    # for i, doc in enumerate(docs, 1):
    for i, doc in enumerate(docs, 1):
        doc_id = doc["id"]
        filename = doc["filename"]
        doc_type = doc["detected_type"]

        print(f"[{i}/{len(docs)}] {filename}  ({doc_type})")

        # Pull raw text from DB
        text = get_raw_text(doc_id)
        if not text:
            print(f"         → no raw text, skipping")
            skipped += 1
            continue

        # Extract
        result = extract_structure(doc_type, text[: TEXT_LIMIT * 6])

        if result["status"] != "ok":
            print(f"         → {result['status']}")
            errors += 1
            continue

        # Write to DB
        try:
            write_tags(doc_id, result.get("tags", {}))
            write_blocks(doc_id, result.get("blocks", []))
            update_doc_status(doc_id, result.get("has_renderable_content", False))

            block_count = len(result.get("blocks", []))
            print(f"         → {block_count} blocks, tags written")
            ok += 1
            print(
                f"[{i}/{len(docs)}] {filename} → {block_count} blocks written",
                flush=True,
            )

        except Exception as e:
            print(f"         → DB write error: {e}")
            errors += 1
    print(f"\nDone. ok={ok}, skipped={skipped}, errors={errors}")


if __name__ == "__main__":
    main()
