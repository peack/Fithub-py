def main():
    from tqdm import tqdm

    docs = get_nutrition_docs()
    print(f"Found {len(docs)} nutrition guide docs\n")

    # ── Step 1: Build samples (cached) ────────────────────────────────────────
    if PREPARED_CACHE.exists():
        print("Loading cached samples...")
        with open(PREPARED_CACHE, "r", encoding="utf-8") as f:
            prepared = json.load(f)
        print(f"Loaded {len(prepared)} cached docs\n")
    else:
        print("Building samples from DB...")
        prepared = []
        for doc in tqdm(docs, desc="Sampling docs", unit="doc"):
            text = get_full_text(doc["id"])
            if not text:
                continue
            sampled = build_sample(text)
            prepared.append(
                {
                    "id": doc["id"],
                    "filename": doc["filename"],
                    "structure_notes": doc["structure_notes"],
                    "calculated_score": score_quality(text),
                    "toc": sampled["toc"],
                    "sample": sampled["sample"],
                }
            )

        with open(PREPARED_CACHE, "w", encoding="utf-8") as f:
            json.dump(prepared, f, ensure_ascii=False)
        print(f"\nSamples cached — {len(prepared)} docs\n")

    # Save quality scores reference
    scores = sorted(
        [
            {
                "filename": d["filename"],
                "calculated_score": d["calculated_score"],
                "has_toc": d["toc"] is not None,
            }
            for d in prepared
        ],
        key=lambda x: x["calculated_score"],
        reverse=True,
    )

    with open(OUTPUT_DIR / "quality_scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    # ── Step 2: Process batches ────────────────────────────────────────────────
    batches = [
        prepared[i : i + BATCH_SIZE] for i in range(0, len(prepared), BATCH_SIZE)
    ]
    total = len(batches)
    print(f"{total} batches of up to {BATCH_SIZE} docs each\n")

    all_results = []
    all_patterns = []
    completed = 0
    skipped = 0
    failed = 0

    with tqdm(total=total, desc="Analyzing batches", unit="batch") as pbar:
        for batch_num, batch in enumerate(batches, 1):
            batch_path = OUTPUT_DIR / f"batch_{batch_num:02d}.json"

            # ── Resume: skip completed batches ────────────────────────────────
            if batch_path.exists():
                with open(batch_path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                all_results.extend(parsed.get("documents", []))
                all_patterns.extend(parsed.get("batch_patterns", []))
                skipped += 1
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"skip batch {batch_num}",
                    }
                )
                pbar.update(1)
                continue

            # ── Process batch ─────────────────────────────────────────────────
            pbar.set_postfix(
                {
                    "done": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "status": f"processing batch {batch_num}",
                }
            )

            raw = ""
            try:
                response = llm.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": "/no_think You are a document analyst. Respond only with valid JSON.",
                        },
                        {"role": "user", "content": build_batch_prompt(batch)},
                    ],
                    temperature=0.1,
                    max_tokens=MAX_TOKENS,
                )
                raw = response.choices[0].message.content.strip()

                if "<think>" in raw:
                    raw = raw.split("</think>")[-1].strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                    raw = raw.strip().rstrip("```").strip()

                parsed = json.loads(raw)

                # Save batch immediately
                with open(batch_path, "w", encoding="utf-8") as f:
                    json.dump(parsed, f, indent=2, ensure_ascii=False)

                all_results.extend(parsed.get("documents", []))
                all_patterns.extend(parsed.get("batch_patterns", []))
                completed += 1

                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} ok",
                    }
                )

            except json.JSONDecodeError as e:
                failed += 1
                err_path = OUTPUT_DIR / f"batch_{batch_num:02d}_raw.txt"
                with open(err_path, "w", encoding="utf-8") as f:
                    f.write(raw)
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} parse error",
                    }
                )

            except Exception as e:
                failed += 1
                pbar.set_postfix(
                    {
                        "done": completed,
                        "skipped": skipped,
                        "failed": failed,
                        "status": f"batch {batch_num} error: {str(e)[:30]}",
                    }
                )

            pbar.update(1)

    # ── Step 3: Combined output ────────────────────────────────────────────────
    batches_done = len(
        [
            b
            for b in range(1, total + 1)
            if (OUTPUT_DIR / f"batch_{b:02d}.json").exists()
        ]
    )

    print(f"\n{'=' * 50}")
    print(f"Batches: {batches_done}/{total} complete")
    print(f"Docs analyzed: {len(all_results)}")

    if failed > 0:
        print(f"Failed batches: {failed} — rerun to retry")

    if batches_done == total:
        tier_summary = {}
        for d in all_results:
            t = d.get("extraction_tier", "unknown")
            tier_summary[t] = tier_summary.get(t, 0) + 1

        combined = {
            "total_docs": len(all_results),
            "tier_summary": tier_summary,
            "all_patterns": all_patterns,
            "documents": all_results,
        }

        with open(COMBINED_PATH, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)

        print(f"\nTier breakdown:")
        for tier, count in sorted(tier_summary.items()):
            print(f"  {tier}: {count}")
        print(f"\nCombined saved to {COMBINED_PATH}")
    else:
        print(f"\nRerun script to complete remaining {total - batches_done} batches")


if __name__ == "__main__":
    main()
