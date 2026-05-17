from app.api.config import settings
from openai import OpenAI
from supabase import create_client


def get_supabase():
    """Get Supabase client instance."""
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)


def get_embedding_client():
    """Get embedding LLM client."""
    return OpenAI(api_key="no-key", base_url=settings.EMB_BASE)


def get_llm_client():
    """Get chat LLM client."""
    return OpenAI(api_key="no-key", base_url=settings.LLM_BASE)
