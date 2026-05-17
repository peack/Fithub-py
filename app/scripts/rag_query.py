# app/scripts/rag_query.py
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Config ────────────────────────────────────────────────────────────────────
EMB_MODEL = "bge-m3-Q8_0.gguf"
EMB_BASE = "http://localhost:8082/v1"
LLM_MODEL = "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"
LLM_BASE = "http://localhost:8081/v1"
TOP_K = 8  # chunks to retrieve
MAX_TOKENS = 1500  # generation limit

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
emb = OpenAI(api_key="no-key", base_url=EMB_BASE)
llm = OpenAI(api_key="no-key", base_url=LLM_BASE)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


# ── Retrieval ─────────────────────────────────────────────────────────────────
def embed_query(query: str) -> list[float]:
    response = emb.embeddings.create(model=EMB_MODEL, input=[query])
    return response.data[0].embedding


def format_vector(v: list[float]) -> str:
    return "[" + ",".join(str(x) for x in v) + "]"


def retrieve_chunks(
    query: str,
    top_k: int = TOP_K,
    doc_type: str = None,  # filter by workout_program or nutrition_guide
    document_id: str = None,  # filter to specific doc
) -> list[dict]:
    """Embed query and retrieve most similar chunks."""

    vector = embed_query(query)
    formatted = format_vector(vector)

    # Build RPC call for vector similarity search
    params = {
        "query_embedding": formatted,
        "match_count": top_k,
    }

    if doc_type:
        params["filter_doc_type"] = doc_type
    if document_id:
        params["filter_document_id"] = document_id

    result = db.rpc("match_chunks", params).execute()
    return result.data


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("filename", "Unknown source")
        content = chunk.get("content", "")
        parts.append(f"[Source {i}: {source}]\n{content}")
    return "\n\n---\n\n".join(parts)


# ── Generation ────────────────────────────────────────────────────────────────
def generate_answer(query: str, context: str) -> str:
    prompt = f"""You are a knowledgeable fitness and nutrition assistant.
Answer the user's question using ONLY the provided context from fitness documents.
Be specific and practical. Cite sources when possible.
If the context doesn't contain enough information, say so clearly.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

    response = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert fitness coach. Answer based on the provided context only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


# ── Main RAG pipeline ─────────────────────────────────────────────────────────
def rag_query(
    query: str,
    doc_type: str = None,
    document_id: str = None,
    verbose: bool = True,
) -> dict:
    if verbose:
        log.info(f"\nQuery: {query}")
        log.info(f"Retrieving top {TOP_K} chunks...")

    # Retrieve
    chunks = retrieve_chunks(query, TOP_K, doc_type, document_id)

    if verbose:
        log.info(f"Retrieved {len(chunks)} chunks")
        for c in chunks:
            log.info(
                f"  [{c.get('similarity', 0):.3f}] {c.get('filename', '')[:50]} — {c.get('content', '')[:80]}"
            )

    if not chunks:
        return {"answer": "No relevant content found.", "chunks": []}

    # Generate
    context = build_context(chunks)
    answer = generate_answer(query, context)

    if verbose:
        log.info(f"\nAnswer:\n{answer}")

    return {"answer": answer, "chunks": chunks}


# ── CLI for testing ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "How should I structure a push day workout?",
        "What are the best exercises for glute development?",
        "How much protein should I eat to build muscle?",
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        result = rag_query(query, doc_type="workout_program")
        print(f"\nANSWER:\n{result['answer']}")
        print("=" * 60)
