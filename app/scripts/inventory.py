import json
import os
from collections import defaultdict

import fitz  # PyMuPDF
from tqdm import tqdm

ROOT_DIR = r"C:\Project\Fithub\pdfs"  # change if PDFs are in subfolder

total_pdfs = 0
total_pages = 0
folder_stats = defaultdict(lambda: {"pdf_count": 0, "pages": 0})
problem_files = []

print("Scanning PDFs...")

for root, dirs, files in os.walk(ROOT_DIR):
    for file in files:
        if not file.lower().endswith(".pdf"):
            continue

        if file.startswith("._"):
            continue

        filepath = os.path.join(root, file)
        folder_name = os.path.basename(root)

        try:
            doc = fitz.open(filepath)
            page_count = len(doc)
            doc.close()

            total_pdfs += 1
            total_pages += page_count

            folder_stats[folder_name]["pdf_count"] += 1
            folder_stats[folder_name]["pages"] += page_count

        except Exception as e:
            problem_files.append({"file": filepath, "error": str(e)})

summary = {
    "total_pdfs": total_pdfs,
    "total_pages": total_pages,
    "average_pages_per_pdf": round(total_pages / total_pdfs, 2) if total_pdfs else 0,
    "folders": folder_stats,
    "problem_files": problem_files,
}

# Save report
with open("inventory_report.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n===== INVENTORY COMPLETE =====")
print(f"Total PDFs: {total_pdfs}")
print(f"Total Pages: {total_pages}")
print(f"Average Pages per PDF: {summary['average_pages_per_pdf']}")
print(f"Problem Files: {len(problem_files)}")
print("\nReport saved as inventory_report.json")
