# app/scripts/backfill_triage.py
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent

load_dotenv(dotenv_path=APP_DIR / ".env")

db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

COMBINED = PROJECT_DIR / "output" / "nutrition_analysis" / "combined_analysis.json"
SCORES_PATH = PROJECT_DIR / "output" / "nutrition_analysis" / "quality_scores.json"


def main():
    # Load combined analysis
    with open(COMBINED, encoding="utf-8") as f:
        data = json.load(f)

    # Load calculated scores
    with open(SCORES_PATH, encoding="utf-8") as f:
        scores = json.load(f)

    # Build filename → calculated_score map
    score_map = {s["filename"]: s["calculated_score"] for s in scores}

    docs = data.get("documents", [])
    print(f"Backfilling {len(docs)} docs...\n")

    ok = skipped = errors = 0

    for doc in docs:
        filename = doc.get("filename")
        tier = doc.get("extraction_tier")
        quality_assess = doc.get("quality_assessment")
        calc_score = score_map.get(filename)

        if not filename or not tier:
            print(f"  SKIP (missing data): {filename}")
            skipped += 1
            continue

        # Composite quality score
        # calculated_score (regex) + LLM assessment combined
        assessment_map = {"high": 1.0, "medium": 0.6, "low": 0.2}
        llm_score = assessment_map.get(quality_assess, 0.5)
        final_score = (
            round((calc_score + llm_score) / 2, 3) if calc_score else llm_score
        )

        try:
            # Find document by filename
            result = (
                db.table("fithub_documents")
                .select("id")
                .eq("filename", filename)
                .single()
                .execute()
            )

            if not result.data:
                print(f"  NOT FOUND in DB: {filename}")
                skipped += 1
                continue

            doc_id = result.data["id"]

            # Update extraction_tier and quality_score
            db.table("fithub_documents").update(
                {
                    "extraction_tier": tier,
                    "quality_score": final_score,
                }
            ).eq("id", doc_id).execute()

            print(f"  ✓ {filename[:50]:50s} tier={tier:12s} score={final_score}")
            ok += 1

        except Exception as e:
            print(f"  ERROR: {filename}: {e}")
            errors += 1

    print(f"\nDone. ok={ok}, skipped={skipped}, errors={errors}")

    # Quick summary
    print("\nTier distribution in DB:")
    result = (
        db.table("fithub_documents")
        .select("extraction_tier")
        .not_.is_("extraction_tier", "null")
        .execute()
    )

    tiers = {}
    for r in result.data:
        t = r["extraction_tier"]
        tiers[t] = tiers.get(t, 0) + 1
    for tier, count in sorted(tiers.items()):
        print(f"  {tier:15s}: {count}")


if __name__ == "__main__":
    main()
