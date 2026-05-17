# app/scripts/analyze_remaining_docs.py
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent


load_dotenv(dotenv_path=APP_DIR / ".env")

db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
llm = OpenAI(api_key="no-key", base_url="http://localhost:8080/v1")  # big model
MODEL = os.getenv("BIG_QWEN_MODEL")  # or google_gemma-3-4b-it-Q4_K_M.gguf
DUMP_PATH = PROJECT_DIR / "output" / "remaining_docs_dump.txt"
ANALYSIS_PATH = PROJECT_DIR / "output" / "remaining_docs_analysis.json"
SAMPLE_CHARS = 1500
MAX_TOKENS = 8000
SPLIT = True  # process in two halves

TARGET_TYPES = ["nutrition_guide"]


def get_remaining_docs():
    result = (
        db.table("fithub_documents")
        .select("id, filename, detected_type, structure_notes, confidence")
        .in_("detected_type", TARGET_TYPES)
        .execute()
    )
    return result.data


def get_text_sample(document_id: str, chars: int) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    if result.data and result.data.get("full_text"):
        return result.data["full_text"][:chars]
    return ""


def build_dump(docs: list) -> str:
    """Build a single text dump of all doc samples."""
    lines = []
    lines.append(f"CORPUS ANALYSIS DUMP — {len(docs)} documents\n")
    lines.append("=" * 80 + "\n")

    for i, doc in enumerate(docs, 1):
        text = get_text_sample(doc["id"], SAMPLE_CHARS)
        if not text:
            continue

        lines.append(f"\n[DOC {i}/{len(docs)}]")
        lines.append(f"Type     : {doc['detected_type']}")
        lines.append(f"File     : {doc['filename']}")
        lines.append(f"Notes    : {doc['structure_notes']}")
        lines.append(f"Confidence: {doc['confidence']}")
        lines.append("-" * 40)
        lines.append(text)
        lines.append("=" * 80)

    return "\n".join(lines)


def extract_toc(text: str, scan_chars: int = 4000) -> str | None:
    """Look for table of contents in first scan_chars."""
    sample = text[:scan_chars].lower()

    # TOC indicators
    toc_patterns = [
        r"table of contents",
        r"contents\n",
        r"index\n",
        r"chapter \d+",
        r"\d+\.\s+[A-Z][a-z]+.*\n.*\d+\.\s+[A-Z]",  # numbered sections
        r"\.{4,}\s*\d+",  # dots followed by page numbers
    ]

    for pattern in toc_patterns:
        if re.search(pattern, sample):
            # Return the section around the TOC
            match = re.search(pattern, sample)
            start = max(0, match.start() - 100)
            return text[start : start + 1500]

    return None


def score_quality(text: str) -> dict:
    text_lower = text.lower()
    total_chars = len(text)

    # High value signals
    has_specific_numbers = bool(
        re.search(r"\d+\.?\d*\s*(g|mg|kcal|cal|oz|lb|kg|%)", text_lower)
    )

    has_macro_breakdown = bool(
        re.search(r"protein|carb|fat.*\d+g|\d+g.*(protein|carb|fat)", text_lower)
    )

    has_meal_examples = bool(
        re.search(
            r"(breakfast|lunch|dinner|snack|meal \d+).*\n.*(cup|oz|g|\d+)", text_lower
        )
    )

    has_progression = bool(
        re.search(r"week \d+|phase \d+|day \d+|stage \d+", text_lower)
    )

    has_food_lists = bool(
        re.search(r"(chicken|rice|oats|eggs|salmon|turkey|beef|potato)", text_lower)
    )

    has_calorie_guidance = bool(
        re.search(r"(tdee|calori|deficit|surplus|maintenance)", text_lower)
    )

    has_timing = bool(
        re.search(
            r"(pre.workout|post.workout|before bed|upon waking|fasted)", text_lower
        )
    )

    # Fluff signals
    fluff_matches = len(
        re.findall(
            r"(believe in yourself|you can do this|amazing journey|"
            r"transform your life|disclaimer|all rights reserved|"
            r"consult.*physician|not.*medical advice)",
            text_lower,
        )
    )

    fluff_ratio = min(fluff_matches / max(total_chars / 1000, 1), 1.0)

    # Composite score
    value_signals = sum(
        [
            has_specific_numbers,
            has_macro_breakdown,
            has_meal_examples,
            has_progression,
            has_food_lists,
            has_calorie_guidance,
            has_timing,
        ]
    )

    quality_score = round((value_signals / 7) * (1 - fluff_ratio * 0.3), 2)

    return {
        "has_specific_numbers": has_specific_numbers,
        "has_macro_breakdown": has_macro_breakdown,
        "has_meal_examples": has_meal_examples,
        "has_progression": has_progression,
        "has_food_lists": has_food_lists,
        "has_calorie_guidance": has_calorie_guidance,
        "has_timing": has_timing,
        "fluff_ratio": round(fluff_ratio, 3),
        "quality_score": quality_score,
    }


def analyze_dump(dump_text: str, doc_count: int) -> tuple[dict, str]:
    """Send full dump to big model for pattern analysis."""

    prompt = f"""You are analyzing a corpus of {doc_count} fitness nutrition guide documents.

    Identify recurring structural patterns across ALL documents.

    For each pattern describe:
    1. What type of content it represents
    2. What fields are consistently extractable
    3. How common it is across the corpus
    4. What UI component it would map to
    5. Example document names that match

    Then propose:
    - A schema for nutrition_guide documents
    - Which documents are worth deep extraction vs summary only
    - Which are too unstructured to extract reliably

    CORPUS DUMP:
    ---
    {dump_text[:80000]}
    ---

    Respond as JSON:
    {{
      "patterns": [
        {{
          "name": "pattern name",
          "description": "what this structure looks like",
          "frequency": "X of Y docs",
          "extractable_fields": [],
          "ui_component": "suggested component name",
          "example_docs": []
        }}
      ],
      "nutrition_schema": {{
        "recommended_fields": [],
        "notes": ""
      }},
      "extraction_recommendations": {{
        "deep_extract": [],
        "summary_only": [],
        "skip": []
      }}
    }}"""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "/no_think You are a data architect analyzing document structures. Respond only with valid JSON.",
            },
            {"role": "user", "content": prompt},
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

    return json.loads(raw), raw


def main():
    docs = get_remaining_docs()
    print(f"Found {len(docs)} docs to analyze\n")

    # Split into batches
    if SPLIT:
        mid = len(docs) // 2
        batches = [docs[:mid], docs[mid:]]
    else:
        batches = [docs]

    all_analyses = []

    for batch_num, batch in enumerate(batches, 1):
        print(f"--- Batch {batch_num}/{len(batches)} ({len(batch)} docs) ---")

        # Build dump for this batch
        print("Building text dump...")
        dump = build_dump(batch)

        batch_dump_path = PROJECT_DIR / "output" / f"dump_batch_{batch_num}.txt"
        with open(batch_dump_path, "w", encoding="utf-8") as f:
            f.write(dump)
        print(f"Dump saved ({len(dump):,} chars)\n")

        # Run analysis
        print("Sending to model...")
        raw_response = ""
        try:
            analysis, raw_response = analyze_dump(dump, len(batch))
            all_analyses.append(analysis)

            batch_path = PROJECT_DIR / "output" / f"analysis_batch_{batch_num}.json"
            with open(batch_path, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"Analysis saved to {batch_path}")
            print(f"Patterns found: {len(analysis.get('patterns', []))}")
            for p in analysis.get("patterns", []):
                print(f"  → {p['name']} ({p['frequency']})")

        except json.JSONDecodeError as e:
            print(f"Parse error on batch {batch_num}: {e}")
            raw_path = PROJECT_DIR / "output" / f"analysis_raw_batch_{batch_num}.txt"
            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(raw_response)
            print(f"Raw response saved to {raw_path}")

    # Save combined if both succeeded
    if len(all_analyses) == len(batches):
        print("\nSaving combined analysis...")
        combined = {
            "patterns": [],
            "nutrition_schema": {},
            "extraction_recommendations": {
                "deep_extract": [],
                "summary_only": [],
                "skip": [],
            },
        }
        for a in all_analyses:
            combined["patterns"].extend(a.get("patterns", []))
            combined["nutrition_schema"] = a.get("nutrition_schema", {})
            for k in combined["extraction_recommendations"]:
                combined["extraction_recommendations"][k].extend(
                    a.get("extraction_recommendations", {}).get(k, [])
                )

        with open(ANALYSIS_PATH, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)
        print(f"Combined analysis saved to {ANALYSIS_PATH}")


if __name__ == "__main__":
    main()
