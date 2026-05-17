# app/scripts/analyze_nutrition_docs.py
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
llm = OpenAI(api_key="no-key", base_url="http://localhost:8080/v1")
MODEL = os.getenv("BIG_QWEN_MODEL")  # check /v1/models for exact string
MAX_TOKENS = 10000

# ── Sampling config ───────────────────────────────────────────────────────────
SKIP_START = 2000
TOC_SCAN = 4000
SAMPLE_EARLY = 2000
SAMPLE_MIDDLE = 4000
SAMPLE_END = 2000
BATCH_SIZE = 10

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_DIR / "output" / "nutrition_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COMBINED_PATH = OUTPUT_DIR / "combined_analysis.json"
PREPARED_CACHE = OUTPUT_DIR / "prepared_docs.json"


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_nutrition_docs() -> list:
    result = (
        db.table("fithub_documents")
        .select("id, filename, detected_type, structure_notes, confidence")
        .eq("detected_type", "nutrition_guide")
        .execute()
    )
    return result.data


def get_full_text(document_id: str) -> str:
    result = (
        db.table("fithub_raw_text")
        .select("full_text")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    return result.data.get("full_text", "") if result.data else ""


def extract_toc(text: str) -> str | None:
    sample = text[:TOC_SCAN]
    sample_lower = sample.lower()

    toc_patterns = [
        r"table of contents",
        r"contents\s*\n",
        r"chapter \d+",
        r"\d+\.\s+[A-Z][a-z]+.{0,40}\n.{0,10}\d+\.\s+[A-Z]",
        r"\.{4,}\s*\d+",
    ]

    for pattern in toc_patterns:
        match = re.search(pattern, sample_lower)
        if match:
            start = max(0, match.start() - 50)
            return sample[start : start + 1500].strip()

    return None


def score_quality(text: str) -> float:
    t = text.lower()

    signals = [
        bool(re.search(r"\d+\.?\d*\s*(g|mg|kcal|cal|oz|lb|kg|%)", t)),
        bool(
            re.search(r"(protein|carb|fat).{0,20}\d+g|\d+g.{0,20}(protein|carb|fat)", t)
        ),
        bool(re.search(r"(breakfast|lunch|dinner|snack|meal \d+)", t)),
        bool(re.search(r"week \d+|phase \d+|day \d+", t)),
        bool(re.search(r"(tdee|calori|deficit|surplus|maintenance)", t)),
        bool(re.search(r"(pre.workout|post.workout|fasted|upon waking)", t)),
        bool(re.search(r"(chicken|rice|oats|eggs|salmon|turkey|beef|potato)", t)),
    ]

    fluff_count = len(
        re.findall(
            r"(disclaimer|all rights reserved|consult.*physician|not.*medical advice)",
            t,
        )
    )

    raw_score = sum(signals) / len(signals)
    penalty = min(fluff_count * 0.05, 0.3)
    return round(raw_score * (1 - penalty), 2)


def build_sample(text: str) -> dict:
    toc = extract_toc(text)
    body = text[SKIP_START:]
    body_len = len(body)

    if body_len < 500:
        return {"toc": toc, "sample": text[:500]}

    third = body_len // 3
    early = body[:SAMPLE_EARLY]
    middle = body[third - SAMPLE_MIDDLE // 2 : third + SAMPLE_MIDDLE // 2]
    end = body[-SAMPLE_END:]

    sample = f"{early}\n[...]\n{middle}\n[...]\n{end}"
    return {"toc": toc, "sample": sample}


def build_batch_prompt(batch: list) -> str:
    docs_text = ""
    for i, doc in enumerate(batch, 1):
        toc_section = f"TOC:\n{doc['toc']}\n" if doc.get("toc") else "TOC: not found\n"
        docs_text += f"""
[DOC {i}]
File: {doc["filename"]}
Calculated Quality Score: {doc["calculated_score"]}
{toc_section}
Sample:
{doc["sample"]}
{"=" * 60}
"""

    return f"""/no_think
You are analyzing {len(batch)} fitness nutrition documents.
For each document identify its structure and extraction potential.

{docs_text}

Respond ONLY with valid JSON — no markdown, no preamble:
{{
  "documents": [
    {{
      "filename": "",
      "quality_assessment": "high|medium|low",
      "quality_notes": "one sentence",
      "extraction_tier": "deep|standard|summary_only|skip",
      "detected_patterns": [],
      "extractable_fields": [],
      "ui_components": [],
      "has_toc": false,
      "notes": ""
    }}
  ],
  "batch_patterns": [
    {{
      "name": "",
      "frequency": "X of {len(batch)} docs",
      "extractable_fields": [],
      "ui_component": ""
    }}
  ]
}}"""


def main():
    from tqdm import tqdm

    docs = get_nutrition_docs()
    print(f"Found {len(docs)} nutrition guide docs\n")

    # ── Step 1: Build samples (cached) ────────────────────────────────────────
    if PREPARED_CACHE.exists():
        print("Loading cached samples...")
        with open(PREPARED_CACHE, "r", encoding="utf-8") as f:
            prepared = json.load(f)
        print(f"Loaded {len(prepared)} cached docs\n")
    else:
        print("Building samples from DB...")
        prepared = []
        for doc in tqdm(docs, desc="Sampling docs", unit="doc"):
            text = get_full_text(doc["id"])
            if not text:
                continue
            sampled = build_sample(text)
            prepared.append(
                {
                    "id": doc["id"],
                    "filename": doc["filename"],
                    "structure_notes": doc["structure_notes"],
                    "calculated_score": score_quality(text),
                    "toc": sampled["toc"],
                    "sample": sampled["sample"],
                }
            )

        with open(PREPARED_CACHE, "w", encoding="utf-8") as f:
            json.dump(prepared, f, ensure_ascii=False)
        print(f"\nSamples cached — {len(prepared)} docs\n")

    # Save quality scores reference
    scores = sorted(
        [
            {
                "filename": d["filename"],
                "calculated_score": d["calculated_score"],
                "has_toc": d["toc"] is not None,
            }
            for d in prepared
        ],
        key=lambda x: x["calculated_score"],
        reverse=True,
    )

    with open(OUTPUT_DIR / "quality_scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    # ── Step 2: Process batches ────────────────────────────────────────────────
    batches = [
        prepared[i : i + BATCH_SIZE] for i in range(0, len(prepared), BATCH_SIZE)
    ]
    total = len(batches)
    print(f"{total} batches of up to {BATCH_SIZE} docs each\n")

    all_results = []
    all_patterns = []
    completed = 0
    skipped = 0
    failed = 0

    with tqdm(total=total, desc="Analyzing batches", unit="batch") as pbar:
        for batch_num, batch in enumerate(batches, 1):
            batch_path = OUTPUT_DIR / f"batch_{batch_num:02d}.json"

            # ── Resume: skip completed batches ────────────────────────────────
            if batch_path.exists():
                with open(batch_path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                all_results.extend(parsed.get("documents", []))
                all_patterns.extend(parsed.get("batch_patterns", []))
                skipped += 1
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"skip batch {batch_num}",
                    }
                )
                pbar.update(1)
                continue

            # ── Process batch ─────────────────────────────────────────────────
            pbar.set_postfix(
                {
                    "done": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "status": f"processing batch {batch_num}",
                }
            )

            raw = ""
            try:
                response = llm.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": "/no_think You are a document analyst. Respond only with valid JSON.",
                        },
                        {"role": "user", "content": build_batch_prompt(batch)},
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

                parsed = json.loads(raw)

                # Save batch immediately
                with open(batch_path, "w", encoding="utf-8") as f:
                    json.dump(parsed, f, indent=2, ensure_ascii=False)

                all_results.extend(parsed.get("documents", []))
                all_patterns.extend(parsed.get("batch_patterns", []))
                completed += 1

                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} ok",
                    }
                )

            except json.JSONDecodeError as e:
                failed += 1
                err_path = OUTPUT_DIR / f"batch_{batch_num:02d}_raw.txt"
                with open(err_path, "w", encoding="utf-8") as f:
                    f.write(raw)
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} parse error",
                    }
                )

            except Exception as e:
                failed += 1
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} error: {str(e)[:30]}",
                    }
                )

            pbar.update(1)

    # ── Step 3: Combined output ────────────────────────────────────────────────
    batches_done = len(
        [
            b
            for b in range(1, total + 1)
            if (OUTPUT_DIR / f"batch_{b:02d}.json").exists()
        ]
    )

    print(f"\n{'=' * 50}")
    print(f"Batches: {batches_done}/{total} complete")
    print(f"Docs analyzed: {len(all_results)}")

    if failed > 0:
        print(f"Failed batches: {failed} — rerun to retry")

    if batches_done == total:
        tier_summary = {}
        for d in all_results:
            t = d.get("extraction_tier", "unknown")
            tier_summary[t] = tier_summary.get(t, 0) + 1

        combined = {
            "total_docs": len(all_results),
            "tier_summary": tier_summary,
            "all_patterns": all_patterns,
            "documents": all_results,
        }

        with open(COMBINED_PATH, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)

        print(f"\nTier breakdown:")
        for tier, count in sorted(tier_summary.items()):
            print(f"  {tier}: {count}")
        print(f"\nCombined saved to {COMBINED_PATH}")
    else:
        print(f"\nRerun script to complete remaining {total - batches_done} batches")


if __name__ == "__main__":
    main()
