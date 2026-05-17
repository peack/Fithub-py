# app/scripts/embed_principles.py
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
LOG_DIR = PROJECT_DIR / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Config ────────────────────────────────────────────────────────────────────
EMB_MODEL = "bge-m3-Q8_0.gguf"
EMB_BASE = "http://localhost:8082/v1"
BATCH_SIZE = 32  # embed this many texts per API call

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"embeddings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ── Clients ───────────────────────────────────────────────────────────────────
db = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
emb = OpenAI(api_key="no-key", base_url=EMB_BASE)


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_embedding(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts."""
    response = emb.embeddings.create(model=EMB_MODEL, input=texts)
    return [r.embedding for r in response.data]


def embed_table(table: str, text_col: str, label: str):
    log.info(f"\n{'=' * 60}")
    log.info(f"Embedding {label}")
    log.info(f"{'=' * 60}")

    result = (
        db.table(table).select("id, " + text_col).is_("embedding", "null").execute()
    )

    rows = result.data
    log.info(f"Found {len(rows)} rows to embed")

    if not rows:
        log.info("Nothing to do.")
        return

    ok = errors = 0
    batches = [rows[i : i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]

    with tqdm(total=len(rows), desc=label, unit="row") as pbar:
        for batch in batches:
            texts = [r[text_col] for r in batch]
            ids = [r["id"] for r in batch]

            try:
                vectors = get_embedding(texts)

                # Format vectors as strings for pgvector
                formatted = ["[" + ",".join(str(x) for x in v) + "]" for v in vectors]

                db.rpc(
                    "bulk_update_embeddings",
                    {"p_table": table, "p_ids": ids, "p_embeddings": formatted},
                ).execute()

                ok += len(batch)
                pbar.set_postfix({"ok": ok, "errors": errors})
                pbar.update(len(batch))

            except Exception as e:
                log.error(f"Batch error: {e}")
                errors += len(batch)
                pbar.update(len(batch))

    log.info(f"Done. ok={ok}, errors={errors}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("Embedding Pipeline — Principles & Insights")
    log.info(f"Model : {EMB_MODEL}")
    log.info(f"Batch : {BATCH_SIZE}")
    log.info("=" * 60)

    embed_table(table="fithub_principles", text_col="text", label="Principles")

    embed_table(table="fithub_insights", text_col="text", label="Insights")

    log.info("\nAll done.")


if __name__ == "__main__":
    main()
