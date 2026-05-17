from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────────────
class DocType(str, Enum):
    WORKOUT_PROGRAM = "workout_program"
    NUTRITION_GUIDE = "nutrition_guide"
    RECIPE_BOOK = "recipe_book"
    MIXED = "mixed"
    ARTICLE = "article"
    OTHER = "other"


class PrincipleCategory(str, Enum):
    STRENGTH = "strength"
    HYPERTROPHY = "hypertrophy"
    FAT_LOSS = "fat_loss"
    NUTRITION = "nutrition"
    RECOVERY = "recovery"
    MINDSET = "mindset"
    PROGRAMMING = "programming"
    SUPPLEMENTATION = "supplementation"


class InsightType(str, Enum):
    MINDSET = "mindset"
    VISUALIZATION = "visualization"
    ADHERENCE = "adherence"
    SELF_TALK = "self_talk"
    PROGRESS = "progress"
    LIFESTYLE = "lifestyle"
    COMMUNITY = "community"
    IDENTITY = "identity"
    INTUITION = "intuition"


class ConfidenceLevel(str, Enum):
    EXPLICIT = "explicit"
    IMPLICIT = "implicit"


# ── Chat / RAG ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=500, description="User's fitness question"
    )
    doc_type: Optional[DocType] = Field(None, description="Filter by document type")
    document_id: Optional[str] = Field(None, description="Filter to specific document")
    top_k: int = Field(8, ge=1, le=20, description="Number of chunks to retrieve")


class ChatResponse(BaseModel):
    answer: str
    chunks: Optional[List[dict]] = None


# ── Search ─────────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    doc_type: Optional[DocType] = None
    document_id: Optional[str] = None
    top_k: int = Field(8, ge=1, le=20)


class SearchResponse(BaseModel):
    chunks: List[dict]


# ── Documents ──────────────────────────────────────────────────────────────────
class DocumentSummary(BaseModel):
    id: str
    filename: str
    detected_type: DocType
    page_count: int
    size_mb: float
    status: str
    confidence: float


class DocumentsListResponse(BaseModel):
    total: int
    documents: List[DocumentSummary]
    page: int = 1
    page_size: int = 20


# ── Knowledge (Principles / Insights) ──────────────────────────────────────────
class PrincipleResponse(BaseModel):
    id: str
    text: str
    category: PrincipleCategory
    actionable: bool
    confidence: ConfidenceLevel
    source_document: str
    frequency_count: int


class PrinciplesListResponse(BaseModel):
    total: int
    principles: List[PrincipleResponse]
    page: int = 1
    page_size: int = 20


class InsightResponse(BaseModel):
    id: str
    text: str
    insight_type: InsightType
    actionable: bool
    confidence: ConfidenceLevel
    source_document: str


class InsightsListResponse(BaseModel):
    total: int
    insights: List[InsightResponse]
    page: int = 1
    page_size: int = 20


# ── Health ─────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    embedding_model: str
    llm_model: str
