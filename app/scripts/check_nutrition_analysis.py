# app/scripts/check_nutrition_analysis.py
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent.parent
OUTPUT_DIR = PROJECT_DIR / "output" / "nutrition_analysis"
COMBINED_PATH = OUTPUT_DIR / "combined_analysis.json"

# Check which batches exist
batch_files = sorted(OUTPUT_DIR.glob("batch_*.json"))
raw_files = sorted(OUTPUT_DIR.glob("batch_*_raw.txt"))

print(f"Completed batches : {len(batch_files)}")
print(f"Failed batches    : {len(raw_files)}")

if raw_files:
    print("\nFailed batch files:")
    for f in raw_files:
        print(f"  {f.name}")
        # Show first 300 chars of raw output
        content = f.read_text(encoding="utf-8")
        print(f"  Preview: {content[:300]}\n")

# Tally results so far
all_results = []
all_patterns = []
for bf in batch_files:
    with open(bf, encoding="utf-8") as f:
        data = json.load(f)
    all_results.extend(data.get("documents", []))
    all_patterns.extend(data.get("batch_patterns", []))


for bf in batch_files:
    with open(bf, encoding="utf-8") as f:
        data = json.load(f)
    docs = data.get("documents", [])
    unknowns = [d for d in docs if d.get("extraction_tier") == "unknown"]
    if unknowns:
        print(f"{bf.name}: {len(unknowns)} unknowns")
        for u in unknowns:
            print(f"  → {u.get('filename', 'no filename')}")

print(f"\nBatches with unknown tiers:")

for bf in batch_files:
    with open(bf, encoding="utf-8") as f:
        data = json.load(f)
    docs = data.get("documents", [])
    unknowns = [d for d in docs if d.get("extraction_tier") == "unknown"]
    if unknowns:
        print(f"  {bf.name}: {len(unknowns)} unknowns")
        for u in unknowns:
            print(f"    → {u.get('filename', 'no filename')}")

# add temporarily to check script
print("\nDetailed batch breakdown:")
for bf in sorted(batch_files):
    with open(bf, encoding="utf-8") as f:
        data = json.load(f)
    docs = data.get("documents", [])
    tiers = {}
    for d in docs:
        t = d.get("extraction_tier", "MISSING_FIELD")
        tiers[t] = tiers.get(t, 0) + 1
    print(f"  {bf.name}: {len(docs)} docs → {tiers}")

print(f"\nDocs analyzed so far : {len(all_results)}")

tier_summary = {}
for d in all_results:
    t = d.get("extraction_tier", "unknown")
    tier_summary[t] = tier_summary.get(t, 0) + 1

print(f"Tier breakdown:")
for tier, count in sorted(tier_summary.items()):
    print(f"  {tier:15s} : {count}")

quality_summary = {}
for d in all_results:
    q = d.get("quality_assessment", "unknown")
    quality_summary[q] = quality_summary.get(q, 0) + 1

print(f"\nQuality breakdown:")
for q, count in sorted(quality_summary.items()):
    print(f"  {q:15s} : {count}")
