from fastapi import APIRouter, HTTPException

from app.api.config import settings
from app.api.deps import get_embedding_client, get_llm_client, get_supabase
from app.api.models import ChatRequest, ChatResponse, SearchRequest, SearchResponse

router = APIRouter(prefix="/chat", tags=["chat"])


# ── Helpers ────────────────────────────────────────────────────────────────────
def embed_query(query: str) -> list:
    """Embed a query string."""
    emb_client = get_embedding_client()
    response = emb_client.embeddings.create(model=settings.EMB_MODEL, input=[query])
    return response.data[0].embedding


def format_vector(v: list) -> str:
    """Format a vector for Supabase RPC call."""
    return "[" + ",".join(str(x) for x in v) + "]"


def retrieve_chunks(query: str, top_k: int, doc_type, document_id) -> list:
    """Retrieve similar chunks via Supabase RPC."""
    supabase = get_supabase()
    vector = embed_query(query)
    formatted = format_vector(vector)

    params = {"query_embedding": formatted, "match_count": top_k}
    if doc_type:
        params["filter_doc_type"] = doc_type.value
    if document_id:
        params["filter_document_id"] = document_id

    result = supabase.rpc("match_chunks", params).execute()
    return result.data


def build_context(chunks: list) -> str:
    """Format retrieved chunks into context."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("filename", "Unknown")
        content = chunk.get("content", "")
        parts.append(f"[Source {i}: {source}]\n{content}")
    return "\n\n---\n\n".join(parts)


def generate_answer(query: str, context: str) -> str:
    """Generate answer using LLM."""
    llm_client = get_llm_client()

    prompt = f"""You are a knowledgeable fitness and nutrition assistant.
Answer the user's question using ONLY the provided context from fitness documents.
Be specific and practical. Cite sources when possible.
If the context doesn't contain enough information, say so clearly.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

    response = llm_client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert fitness coach. Answer based on the provided context only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=settings.TEMPERATURE,
        max_tokens=settings.MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


# ── Endpoints ──────────────────────────────────────────────────────────────────
@router.get("/health")
def chat_health():
    """Check chat service health."""
    return {
        "status": "ok",
        "embedding_model": settings.EMB_MODEL,
        "llm_model": settings.LLM_MODEL,
    }


@router.post("/", response_model=ChatResponse)
def chat(req: ChatRequest):
    """RAG-powered chat endpoint."""
    if req.top_k > settings.MAX_TOP_K:
        raise HTTPException(
            status_code=400, detail=f"top_k cannot exceed {settings.MAX_TOP_K}"
        )

    chunks = retrieve_chunks(req.query, req.top_k, req.doc_type, req.document_id)

    if not chunks:
        return ChatResponse(
            answer="No relevant content found. Try rephrasing your question."
        )

    context = build_context(chunks)
    answer = generate_answer(req.query, context)

    return ChatResponse(answer=answer, chunks=chunks)


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """Pure vector search — returns chunks without LLM generation."""
    if req.top_k > settings.MAX_TOP_K:
        raise HTTPException(
            status_code=400, detail=f"top_k cannot exceed {settings.MAX_TOP_K}"
        )

    chunks = retrieve_chunks(req.query, req.top_k, req.doc_type, req.document_id)
    return SearchResponse(chunks=chunks)
