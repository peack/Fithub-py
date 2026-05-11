import json
import os
from pathlib import Path

import fitz  # PyMuPDF
from openai import OpenAI

# ── Config && Paths (all absolute, relative to this script) ─────────────────────────────
SCRIPT_DIR = Path(__file__).parent  # app/scripts/
APP_DIR = SCRIPT_DIR.parent  # app/
PROJECT_DIR = APP_DIR.parent  # Project/
PDFS_DIR = PROJECT_DIR / "pdfs"  # Project/pdfs/
INVENTORY_PATH = PROJECT_DIR / "inventory_report.json"  # wherever you saved it
OUTPUT_PATH = PROJECT_DIR / "phase1_classifications.json"
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_PATH = PROJECT_DIR / "output" / "phase1_classifications.json"
INVENTORY_PATH = PROJECT_DIR / "output" / "inventory_report.json"
API_BASE = "http://localhost:8081/v1"
MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"  # whatever name your llama.cpp server uses
TEXT_CHAR_LIMIT = 12000  # ~3k tokens of PDF text
# ──────────────────────────────────────────────────────────────────────────────

client = OpenAI(api_key="no-key", base_url=API_BASE)


def load_existing_results(output_path: str) -> dict:
    """Load already-processed docs so we can skip them on resume."""
    if not os.path.exists(output_path):
        return {}
    with open(output_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    return {r["file"]: r for r in results}


def append_result(output_path: str, result: dict):
    """Append a single result to the growing JSON array."""
    results = []
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    results.append(result)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def extract_text_sample(pdf_path: str, char_limit: int = 12000) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
            if len(text) >= char_limit:
                break
        doc.close()
        return text[:char_limit].strip()
    except Exception as e:
        return f"EXTRACTION_ERROR: {e}"


def is_usable_sample(text: str, min_chars: int = 200) -> bool:
    """Check we have enough text to bother classifying."""
    return not text.startswith("EXTRACTION_ERROR") and len(text) >= min_chars


def classify_document(pdf_path: str, text_sample: str, folder_hint: str) -> dict:
    """Send text sample to local LLM and get classification JSON back."""

    prompt = f"""Folder context (use as a hint): "{folder_hint}"

    Document text sample:
    ---
    {text_sample}
    ---

    Respond ONLY with this JSON structure, nothing else:
    {{"doc_type": "recipe_book|workout_program|nutrition_guide|mixed|article|other", "structure_notes": "1 sentence max", "confidence": 0.0}}
Example:
{{"doc_type": "recipe_book", "structure_notes": "Contains ~30 high-protein breakfast and lunch recipes with macros listed per serving.", "confidence": 0.95}}"""

    try:
        response = client.chat.completions.create(
            model="Qwen3.6-35B-A3B-MXFP4_MOE.gguf",
            messages=[
                {
                    "role": "system",
                    "content": "/no_think You are a document classifier. Respond only with valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=150,
        )
        raw = response.choices[0].message.content.strip()

        # Strip any accidental <think>...</think> blocks just in case
        if "<think>" in raw:
            raw = raw.split("</think>")[-1].strip()

        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip().rstrip("```").strip()

        parsed = json.loads(raw)
        return {"status": "ok", **parsed}

    except json.JSONDecodeError:
        return {"status": "parse_error", "raw_response": raw}
    except Exception as e:
        return {"status": "api_error", "error": str(e)}


def collect_pdf_paths(inventory: dict) -> list[str]:
    problem_files = {p["file"] for p in inventory.get("problem_files", [])}
    pdf_paths = []
    for pdf in PDFS_DIR.rglob("*.pdf"):  # rglob walks all subfolders
        full = str(pdf.resolve())
        if full not in problem_files:
            pdf_paths.append(full)
    return pdf_paths


def main():
    with open(INVENTORY_PATH, "r", encoding="utf-8") as f:
        inventory = json.load(f)

    pdf_paths = collect_pdf_paths(inventory)
    existing = load_existing_results(OUTPUT_PATH)

    print(f"Total PDFs found : {len(pdf_paths)}")
    print(f"Already processed: {len(existing)}")
    print(f"To process       : {len(pdf_paths) - len(existing)}\n")

    for i, pdf_path in enumerate(pdf_paths, 1):
        if pdf_path in existing:
            print(f"[{i}/{len(pdf_paths)}] SKIP  {Path(pdf_path).name}")
            continue

        folder_hint = Path(pdf_path).parent.name
        print(
            f"[{i}/{len(pdf_paths)}] Processing: {Path(pdf_path).name}  (folder: {folder_hint})"
        )

        text_sample = extract_text_sample(pdf_path, TEXT_CHAR_LIMIT)

        if text_sample.startswith("EXTRACTION_ERROR"):
            result = {
                "file": pdf_path,
                "folder": folder_hint,
                "status": "extraction_error",
                "error": text_sample,
            }

        elif not is_usable_sample(text_sample):
            result = {
                "file": pdf_path,
                "folder": folder_hint,
                "status": "image_based_pdf",
                "doc_type": "unknown",
                "structure_notes": "No extractable text — likely scanned/image PDF.",
                "confidence": 0.0,
            }

        else:
            classification = classify_document(pdf_path, text_sample, folder_hint)
            result = {"file": pdf_path, "folder": folder_hint, **classification}

        append_result(OUTPUT_PATH, result)
        print(
            f"         → {result.get('doc_type', result.get('status'))}  "
            f"(confidence: {result.get('confidence', '-')})"
        )

    print("\nDone. Results in:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
