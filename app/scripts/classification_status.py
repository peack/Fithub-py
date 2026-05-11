import json
from collections import Counter

with open("output/phase1_classifications.json") as f:
    data = json.load(f)

types = Counter(d.get("doc_type", "unknown") for d in data)
statuses = Counter(d.get("status", "unknown") for d in data)
low_confidence = [d for d in data if d.get("confidence", 1) < 0.7]

print("Doc types:", dict(types))
print("Statuses:", dict(statuses))
print(f"Low confidence: {len(low_confidence)} docs")
