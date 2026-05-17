"""
DEPRECATED — Document endpoints.

These endpoints are handled by the Next.js backend.
This API is a chat-only microservice; the document
management logic lives in the main app.

Keep this file for reference; do not include in main.py.
"""

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import get_supabase
from app.api.models import DocType

router = APIRouter(prefix="/documents", tags=["documents"])


# ── Endpoints ──────────────────────────────────────────────────────────────────
@router.get("/list")
def list_documents(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    doc_type: DocType = Query(None, description="Filter by document type"),
    status: str = Query(None, description="Filter by status"),
):
    """List documents with pagination."""
    supabase = get_supabase()

    query = supabase.table("fithub_documents").select(
        "id, filename, detected_type, page_count, size_mb, status, confidence",
        count="exact",
    )

    if doc_type:
        query = query.eq("detected_type", doc_type.value)
    if status:
        query = query.eq("status", status)

    from_item = (page - 1) * page_size
    to_item = from_item + page_size - 1
    query = query.range(from_item, to_item)

    result = query.execute()
    total = result.count or len(result.data)

    return {
        "total": total,
        "documents": result.data,
        "page": page,
        "page_size": page_size,
    }


@router.get("/{document_id}")
def get_document(document_id: str):
    """Get document details including tags and sections."""
    supabase = get_supabase()

    doc_result = (
        supabase.table("fithub_documents")
        .select("*")
        .eq("id", document_id)
        .single()
        .execute()
    )

    if not doc_result.data:
        raise HTTPException(status_code=404, detail="Document not found")

    doc = doc_result.data

    # Char count
    text_result = (
        supabase.table("fithub_raw_text")
        .select("char_count")
        .eq("document_id", document_id)
        .single()
        .execute()
    )
    doc["char_count"] = text_result.data.get("char_count", 0) if text_result.data else 0

    # Tags (workout programs)
    if doc.get("detected_type") == "workout_program":
        tags_result = (
            supabase.table("fithub_workout_tags")
            .select("*")
            .eq("document_id", document_id)
            .single()
            .execute()
        )
        doc["tags"] = tags_result.data

    # Sections
    sections_result = (
        supabase.table("fithub_sections")
        .select("*")
        .eq("document_id", document_id)
        .order("sequence_order")
        .execute()
    )
    doc["sections"] = sections_result.data

    return doc


@router.get("/{document_id}/chunks")
def get_document_chunks(
    document_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    """Get chunks for a specific document with pagination."""
    supabase = get_supabase()

    # Verify doc exists
    doc_check = (
        supabase.table("fithub_documents")
        .select("id")
        .eq("id", document_id)
        .single()
        .execute()
    )
    if not doc_check.data:
        raise HTTPException(status_code=404, detail="Document not found")

    # Retrieve chunks
    from_item = (page - 1) * page_size
    to_item = from_item + page_size - 1

    chunks_result = (
        supabase.table("fithub_chunks")
        .select("chunk_index, content")
        .eq("document_id", document_id)
        .order("chunk_index")
        .range(from_item, to_item)
        .execute()
    )

    count_result = (
        supabase.table("fithub_chunks")
        .select("id", count="exact")
        .eq("document_id", document_id)
        .execute()
    )
    total = count_result.count or 0

    return {
        "document_id": document_id,
        "total": total,
        "chunks": chunks_result.data,
        "page": page,
        "page_size": page_size,
    }


@router.get("/stats")
def document_stats():
    """Get document statistics — counts by type and status."""
    supabase = get_supabase()

    types_result = (
        supabase.table("fithub_documents")
        .select("detected_type, count")
        .group("detected_type")
        .execute()
    )
    status_result = (
        supabase.table("fithub_documents")
        .select("status, count")
        .group("status")
        .execute()
    )
    total_result = (
        supabase.table("fithub_documents").select("id", count="exact").execute()
    )

    return {
        "total_documents": total_result.count or 0,
        "by_type": {r["detected_type"]: r["count"] for r in types_result.data},
        "by_status": {r["status"]: r["count"] for r in status_result.data},
    }
