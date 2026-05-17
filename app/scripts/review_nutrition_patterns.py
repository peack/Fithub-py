# app/scripts/review_nutrition_patterns.py
import json
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent.parent
COMBINED = PROJECT_DIR / "output" / "nutrition_analysis" / "combined_analysis.json"

with open(COMBINED, encoding="utf-8") as f:
    data = json.load(f)

# ── Pattern frequency across batches ──────────────────────────────────────────
print("=" * 60)
print("RECURRING PATTERNS ACROSS CORPUS")
print("=" * 60)

pattern_names = Counter()
extractable_map = {}
component_map = {}

for p in data.get("all_patterns", []):
    name = p.get("name", "unknown")
    pattern_names[name] += 1
    extractable_map[name] = p.get("extractable_fields", [])
    component_map[name] = p.get("ui_component", "")

for name, count in pattern_names.most_common():
    print(f"\n  {name} (seen in {count} batches)")
    print(f"  Fields    : {extractable_map.get(name, [])}")
    print(f"  Component : {component_map.get(name, '')}")

# ── Extractable fields frequency ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("MOST COMMON EXTRACTABLE FIELDS")
print("=" * 60)

all_fields = Counter()
for p in data.get("all_patterns", []):
    for f in p.get("extractable_fields", []):
        all_fields[f] += 1

for field, count in all_fields.most_common(20):
    print(f"  {field:35s} {count}")

# ── UI components frequency ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUGGESTED UI COMPONENTS")
print("=" * 60)

all_components = Counter()
for p in data.get("all_patterns", []):
    c = p.get("ui_component", "")
    if c:
        all_components[c] += 1

for comp, count in all_components.most_common():
    print(f"  {comp:35s} {count}")

# ── Per doc detected patterns ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DETECTED PATTERNS PER DOC (top deep tier)")
print("=" * 60)

deep_docs = [d for d in data.get("documents", []) if d.get("extraction_tier") == "deep"]

doc_patterns = Counter()
doc_fields = Counter()

for d in deep_docs:
    for p in d.get("detected_patterns", []):
        doc_patterns[p] += 1
    for f in d.get("extractable_fields", []):
        doc_fields[f] += 1

print(f"\nTop patterns in deep-tier docs ({len(deep_docs)} docs):")
for p, count in doc_patterns.most_common(15):
    print(f"  {p:35s} {count}")

print(f"\nTop extractable fields in deep-tier docs:")
for f, count in doc_fields.most_common(20):
    print(f"  {f:35s} {count}")
