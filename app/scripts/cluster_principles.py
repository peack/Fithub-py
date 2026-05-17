# app/scripts/cluster_principles.py
import ast
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "output" / "clusters"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(dotenv_path=APP_DIR / ".env")

db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))

# ── Config ────────────────────────────────────────────────────────────────────
# Principles clusters per category
PRINCIPLES_CLUSTERS = {
    "strength": 15,
    "hypertrophy": 15,
    "fat_loss": 12,
    "nutrition": 15,
    "recovery": 8,
    "mindset": 8,
    "programming": 12,
    "supplementation": 6,
}

# Insights clusters per type
INSIGHTS_CLUSTERS = {
    "mindset": 12,
    "adherence": 8,
    "progress": 8,
    "lifestyle": 6,
    "self_talk": 6,
    "community": 5,
    "recovery": 5,
    "identity": 5,
    "intuition": 4,
    "visualization": 4,
}

TOP_N_PER_CLUSTER = 1  # best representatives per cluster


# ── Helpers ───────────────────────────────────────────────────────────────────
def fetch_by_category(table: str, category_col: str, category: str) -> list:
    """Fetch all rows for a given category with embeddings."""
    result = (
        db.table(table)
        .select("id, text, embedding")
        .eq(category_col, category)
        .not_.is_("embedding", "null")
        .execute()
    )
    return result.data


def parse_embedding(raw) -> list[float]:
    """Parse embedding whether it's a string, list, or already parsed."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        # Remove brackets and split
        cleaned = raw.strip("[]")
        return [float(x) for x in cleaned.split(",")]
    return raw


def cluster_rows(rows: list, n_clusters: int) -> dict:
    """
    Cluster rows by embedding similarity.
    Returns dict of cluster_id → list of representative rows.
    """
    if len(rows) <= n_clusters:
        # Not enough rows to cluster, return all
        return {0: rows}

    # Build matrix
    vectors = np.array(
        [parse_embedding(r["embedding"]) for r in rows], dtype=np.float32
    )

    # Normalize for cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors_norm = vectors / np.where(norms == 0, 1, norms)

    # KMeans clustering
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(vectors_norm)

    # Find best representatives per cluster
    # = rows closest to cluster centroid
    clusters = {}
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_vectors = vectors_norm[cluster_indices]
        centroid = km.cluster_centers_[cluster_id]

        # Cosine similarity to centroid
        sims = cosine_similarity([centroid], cluster_vectors)[0]
        top_indices = np.argsort(sims)[::-1][:TOP_N_PER_CLUSTER]

        clusters[cluster_id] = [
            {
                **rows[cluster_indices[i]],
                "similarity_to_centroid": float(sims[i]),
                "cluster_size": len(cluster_indices),
            }
            for i in top_indices
        ]

    return clusters


def process_table(table: str, category_col: str, cluster_map: dict, label: str) -> dict:
    """Process all categories for a table."""
    all_results = {}

    print(f"\n{'=' * 60}")
    print(f"Clustering {label}")
    print(f"{'=' * 60}")

    for category, n_clusters in cluster_map.items():
        rows = fetch_by_category(table, category_col, category)

        if not rows:
            print(f"  {category:20s} → no data")
            continue

        clusters = cluster_rows(rows, n_clusters)

        # Flatten to top representatives
        representatives = []
        for cluster_id, reps in clusters.items():
            for r in reps:
                representatives.append(
                    {
                        "text": r["text"],
                        "cluster_id": cluster_id,
                        "cluster_size": r.get("cluster_size", 1),
                        "similarity": r.get("similarity_to_centroid", 1.0),
                    }
                )

        all_results[category] = {
            "total_rows": len(rows),
            "n_clusters": n_clusters,
            "representatives": representatives,
        }

        print(
            f"  {category:20s} → {len(rows):4d} rows → {n_clusters} clusters → {len(representatives)} representatives"
        )

    return all_results


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Installing sklearn if needed...")
    try:
        import sklearn
    except ImportError:
        import subprocess

        subprocess.run(["pip", "install", "scikit-learn", "--break-system-packages"])

    # Cluster principles
    principles_clusters = process_table(
        table="fithub_principles",
        category_col="category",
        cluster_map=PRINCIPLES_CLUSTERS,
        label="Principles",
    )

    # Cluster insights
    insights_clusters = process_table(
        table="fithub_insights",
        category_col="insight_type",
        cluster_map=INSIGHTS_CLUSTERS,
        label="Insights",
    )

    # Save results
    output = {
        "generated_at": datetime.now().isoformat(),
        "principles_clusters": principles_clusters,
        "insights_clusters": insights_clusters,
    }

    out_path = OUTPUT_DIR / "clusters.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nClusters saved to {out_path}")

    # Quick summary
    total_reps = sum(len(v["representatives"]) for v in principles_clusters.values())
    total_insight_reps = sum(
        len(v["representatives"]) for v in insights_clusters.values()
    )

    print(f"\nSummary:")
    print(f"  Principle representatives : {total_reps}")
    print(f"  Insight representatives   : {total_insight_reps}")
    print(f"  Total for guide generation: {total_reps + total_insight_reps}")


if __name__ == "__main__":
    main()
