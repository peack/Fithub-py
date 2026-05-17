# app/scripts/review_clusters.py
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent.parent
CLUSTERS = PROJECT_DIR / "output" / "clusters" / "clusters.json"

with open(CLUSTERS, encoding="utf-8") as f:
    data = json.load(f)

# Print top 5 representatives per category
for category, info in data["principles_clusters"].items():
    print(f"\n{'=' * 60}")
    print(
        f"PRINCIPLES — {category.upper()} ({info['total_rows']} rows → {info['n_clusters']} clusters)"
    )
    print(f"{'=' * 60}")
    for r in info["representatives"][:5]:
        print(f"  [{r['cluster_size']:3d} similar] {r['text'][:100]}")

for itype, info in data["insights_clusters"].items():
    print(f"\n{'=' * 60}")
    print(
        f"INSIGHTS — {itype.upper()} ({info['total_rows']} rows → {info['n_clusters']} clusters)"
    )
    print(f"{'=' * 60}")
    for r in info["representatives"][:5]:
        print(f"  [{r['cluster_size']:3d} similar] {r['text'][:100]}")
