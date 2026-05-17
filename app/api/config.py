import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables
APP_DIR = Path(__file__).parent.parent
load_dotenv(dotenv_path=APP_DIR / ".env")


class Settings:
    # ── Supabase ──────────────────────────────────────────────────────────────
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_SERVICE_KEY: str = os.getenv("SUPABASE_SERVICE_KEY", "")

    # ── LLM Embedding ────────────────────────────────────────────────────────
    EMB_MODEL: str = os.getenv("EMB_MODEL", "bge-m3-Q8_0.gguf")
    EMB_BASE: str = os.getenv("EMB_BASE", "http://localhost:8082/v1")

    # ── LLM Chat ─────────────────────────────────────────────────────────────
    LLM_MODEL: str = os.getenv("LLM_MODEL", "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf")
    LLM_BASE: str = os.getenv("LLM_BASE", "http://localhost:8081/v1")

    # ── RAG Defaults ─────────────────────────────────────────────────────────
    DEFAULT_TOP_K: int = 8
    MAX_TOP_K: int = 20
    MAX_TOKENS: int = 1500
    TEMPERATURE: float = 0.3

    # ── API ──────────────────────────────────────────────────────────────────
    API_TITLE: str = "FitHub AI"
    API_VERSION: str = "0.1.0"
    API_DESCRIPTION: str = "AI-powered fitness knowledge base with RAG retrieval"


settings = Settings()
