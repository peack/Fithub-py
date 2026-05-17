from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.config import settings
from app.api.models import HealthResponse

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    """System health check."""
    return HealthResponse(
        status="ok",
        version=settings.API_VERSION,
        database="supabase" if settings.SUPABASE_URL else "disconnected",
        embedding_model=settings.EMB_MODEL,
        llm_model=settings.LLM_MODEL,
    )


# ── Routers ────────────────────────────────────────────────────────────────────
# This is a chat-only microservice. The Next.js backend handles
# document management, knowledge queries, and frontend serving.
from app.api.routers import chat  # noqa: E402

app.include_router(chat.router, prefix="/api")


# ── Root ───────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    """API root — lists available endpoints."""
    return {
        "name": settings.API_TITLE,
        "version": settings.API_VERSION,
        "docs": "/docs",
        "endpoints": {
            "chat": "/api/chat/",
            "search": "/api/chat/search",
            "health": "/health",
        },
    }
