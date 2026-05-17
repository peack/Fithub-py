"""
DEPRECATED — Knowledge (principles / insights) endpoints.

These endpoints are handled by the Next.js backend.
This API is a chat-only microservice; the knowledge
query logic lives in the main app.

Keep this file for reference; do not include in main.py.
"""

from fastapi import APIRouter, Query

from app.api.deps import get_supabase
from app.api.models import ConfidenceLevel, InsightType, PrincipleCategory

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


# ── Principles ─────────────────────────────────────────────────────────────────
@router.get("/principles")
def list_principles(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: PrincipleCategory = Query(None),
    actionable: bool = Query(None),
    confidence: ConfidenceLevel = Query(None),
    search: str = Query(None, description="Search principle text"),
):
    """List extracted principles with filtering and pagination."""
    supabase = get_supabase()

    query = supabase.table("fithub_principles").select("*", count="exact")

    if category:
        query = query.eq("category", category.value)
    if actionable is not None:
        query = query.eq("actionable", actionable)
    if confidence:
        query = query.eq("confidence", confidence.value)
    if search:
        query = query.ilike("text", f"%{search}%")

    query = query.order("frequency_count", desc=True)

    from_item = (page - 1) * page_size
    to_item = from_item + page_size - 1
    query = query.range(from_item, to_item)

    result = query.execute()
    total = result.count or len(result.data)

    return {
        "total": total,
        "principles": result.data,
        "page": page,
        "page_size": page_size,
    }


# ── Insights ───────────────────────────────────────────────────────────────────
@router.get("/insights")
def list_insights(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    insight_type: InsightType = Query(None),
    actionable: bool = Query(None),
    confidence: ConfidenceLevel = Query(None),
    search: str = Query(None, description="Search insight text"),
):
    """List extracted insights with filtering and pagination."""
    supabase = get_supabase()

    query = supabase.table("fithub_insights").select("*", count="exact")

    if insight_type:
        query = query.eq("insight_type", insight_type.value)
    if actionable is not None:
        query = query.eq("actionable", actionable)
    if confidence:
        query = query.eq("confidence", confidence.value)
    if search:
        query = query.ilike("text", f"%{search}%")

    result = query.execute()
    total = result.count or len(result.data)

    return {
        "total": total,
        "insights": result.data,
        "page": page,
        "page_size": page_size,
    }


# ── Trending ───────────────────────────────────────────────────────────────────
@router.get("/principles/trending")
def trending_principles(limit: int = Query(10, ge=1, le=50)):
    """Most frequently mentioned principles."""
    supabase = get_supabase()

    result = (
        supabase.table("fithub_principles")
        .select("*")
        .order("frequency_count", desc=True)
        .limit(limit)
        .execute()
    )

    return result.data


# ── Cluster Overview ───────────────────────────────────────────────────────────
@router.get("/cluster/overview")
def cluster_overview():
    """Principle counts by category — cluster analysis overview."""
    supabase = get_supabase()

    result = (
        supabase.table("fithub_principles")
        .select("category, count")
        .group("category")
        .order("count", desc=True)
        .execute()
    )

    return {"categories": {r["category"]: r["count"] for r in result.data}}
