# app/scripts/phase4_guides.py
import json
import logging
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
APP_DIR = SCRIPT_DIR.parent
PROJECT_DIR = APP_DIR.parent
LOG_DIR = PROJECT_DIR / "output" / "logs"
GUIDES_DIR = PROJECT_DIR / "output" / "guides"
LOG_DIR.mkdir(parents=True, exist_ok=True)
GUIDES_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(dotenv_path=APP_DIR / ".env")

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8081/v1"
MODEL = "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf"  # verify with /v1/models
MAX_TOKENS = 4000
TEST_MODE = False  # no DB writes
TEST_GUIDE = "Core Training Guide"  # only generate this one
CLUSTERS = PROJECT_DIR / "output" / "clusters" / "clusters.json"  # ← add this

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"phase4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
llm = OpenAI(api_key="no-key", base_url=API_BASE)

# ── Guide definitions ─────────────────────────────────────────────────────────
GUIDES = [
    # Category guides
    {
        "title": "Core Training Guide",
        "guide_type": "category",
        "category": "training",
        "goal": None,
        "principles": ["strength", "hypertrophy", "programming"],
        "insights": ["mindset", "progress"],
        "prompt": """Write a comprehensive Core Training Guide for fitness enthusiasts.
Structure it with clear sections covering:
1. Training Foundations
2. Strength Development
3. Hypertrophy Principles
4. Program Design
5. Progress & Adaptation

Use the principles and insights provided to ground every recommendation in real coaching knowledge.
Write in a clear, authoritative but approachable tone.
Format in markdown with headers, bullet points where appropriate.
Aim for practical, actionable content throughout.""",
    },
    {
        "title": "Core Nutrition Guide",
        "guide_type": "category",
        "category": "nutrition",
        "goal": None,
        "principles": ["nutrition", "fat_loss", "supplementation"],
        "insights": ["lifestyle", "adherence"],
        "prompt": """Write a comprehensive Core Nutrition Guide for fitness enthusiasts.
Structure it with clear sections covering:
1. Nutrition Foundations
2. Macronutrient Principles
3. Meal Timing & Frequency
4. Hydration
5. Supplementation Basics
6. Sustainable Eating Habits

Use the principles and insights provided to ground every recommendation.
Write in a clear, practical tone. Format in markdown.""",
    },
    {
        "title": "Core Recovery Guide",
        "guide_type": "category",
        "category": "recovery",
        "goal": None,
        "principles": ["recovery"],
        "insights": ["lifestyle", "intuition"],
        "prompt": """Write a comprehensive Core Recovery Guide for fitness enthusiasts.
Structure it with clear sections covering:
1. Why Recovery Matters
2. Sleep Optimization
3. Active Recovery Strategies
4. Deload Protocols
5. Stress Management
6. Listening to Your Body

Use the principles and insights provided. Format in markdown.""",
    },
    {
        "title": "Core Mindset Guide",
        "guide_type": "category",
        "category": "mindset",
        "goal": None,
        "principles": ["mindset"],
        "insights": ["mindset", "adherence", "identity", "self_talk", "visualization"],
        "prompt": """Write a comprehensive Core Mindset Guide for fitness enthusiasts.
Structure it with clear sections covering:
1. Building a Fitness Identity
2. Consistency Over Motivation
3. Self-Talk & Mental Framing
4. Visualization Techniques
5. Handling Setbacks
6. Long-term Adherence Strategies

Use the principles and insights provided. Format in markdown.""",
    },
    # Goal guides
    {
        "title": "Fat Loss Playbook",
        "guide_type": "goal",
        "category": None,
        "goal": "fat_loss",
        "principles": ["fat_loss", "nutrition", "programming"],
        "insights": ["adherence", "progress", "self_talk"],
        "prompt": """Write a focused Fat Loss Playbook — a practical action guide.
Structure it with clear sections covering:
1. Fat Loss Fundamentals
2. Calorie & Macro Strategy
3. Training for Fat Loss
4. Cardio Protocols
5. Common Mistakes to Avoid
6. Staying the Course

Keep it direct and actionable. Format in markdown.""",
    },
    {
        "title": "Muscle Building Playbook",
        "guide_type": "goal",
        "category": None,
        "goal": "muscle_gain",
        "principles": ["strength", "hypertrophy", "nutrition", "programming"],
        "insights": ["mindset", "progress", "adherence"],
        "prompt": """Write a focused Muscle Building Playbook — a practical action guide.
Structure it with clear sections covering:
1. Hypertrophy Fundamentals
2. Progressive Overload in Practice
3. Nutrition for Muscle Growth
4. Program Structure
5. Recovery for Growth
6. Tracking Progress

Keep it direct and actionable. Format in markdown.""",
    },
    {
        "title": "Body Recomposition Guide",
        "guide_type": "goal",
        "category": None,
        "goal": "recomposition",
        "principles": ["fat_loss", "strength", "nutrition"],
        "insights": ["adherence", "progress", "mindset"],
        "prompt": """Write a Body Recomposition Guide — losing fat while building muscle simultaneously.
Structure it with clear sections covering:
1. What Recomposition Actually Is
2. Who It Works Best For
3. Nutrition Strategy
4. Training Approach
5. Realistic Expectations
6. Tracking & Adjusting

Keep it realistic and practical. Format in markdown.""",
    },
    {
        "title": "Performance Guide",
        "guide_type": "goal",
        "category": None,
        "goal": "performance",
        "principles": ["strength", "programming", "nutrition", "recovery"],
        "insights": ["mindset", "intuition", "progress"],
        "prompt": """Write a Performance Guide for athletes and fitness enthusiasts focused on performance gains.
Structure it with clear sections covering:
1. Performance vs Aesthetics Mindset
2. Strength & Power Development
3. Conditioning & Endurance
4. Nutrition for Performance
5. Recovery Protocols
6. Peaking & Competition Prep

Keep it focused on output and results. Format in markdown.""",
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_clusters() -> dict:
    with open(CLUSTERS, encoding="utf-8") as f:
        return json.load(f)


def build_knowledge_block(
    clusters: dict, principle_cats: list[str], insight_types: list[str]
) -> str:
    """Build a formatted knowledge block from cluster representatives."""
    lines = []

    lines.append("## PRINCIPLES FROM CORPUS\n")
    for cat in principle_cats:
        info = clusters["principles_clusters"].get(cat)
        if not info:
            continue
        lines.append(f"### {cat.replace('_', ' ').title()}")
        for r in info["representatives"]:
            lines.append(f"- {r['text']}")
        lines.append("")

    lines.append("## INSIGHTS FROM CORPUS\n")
    for itype in insight_types:
        info = clusters["insights_clusters"].get(itype)
        if not info:
            continue
        lines.append(f"### {itype.replace('_', ' ').title()}")
        for r in info["representatives"]:
            lines.append(f"- {r['text']}")
        lines.append("")

    return "\n".join(lines)


def generate_guide(guide_def: dict, clusters: dict) -> str:
    """Generate guide content from cluster representatives."""
    knowledge = build_knowledge_block(
        clusters, guide_def["principles"], guide_def["insights"]
    )

    prompt = f"""{guide_def["prompt"]}

Use these principles and insights extracted from a corpus of {500}+ fitness documents.
Every major claim should reflect these evidence-based principles.
Do not invent information not supported by the principles below.

{knowledge}

Now write the guide:"""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert fitness writer. Write clear, evidence-based, practical fitness guides in markdown format.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,  # slightly higher for better prose
        max_tokens=MAX_TOKENS,
    )

    return response.choices[0].message.content.strip()


def save_guide(guide_def: dict, content: str):
    """Save guide to DB and local markdown file."""
    word_count = len(content.split())

    # Generate summary (first 2-3 sentences)
    summary = ". ".join(content.replace("#", "").split(".")[:3]).strip() + "."

    # Save to DB
    db.table("fithub_guides").insert(
        {
            "title": guide_def["title"],
            "guide_type": guide_def["guide_type"],
            "category": guide_def.get("category"),
            "goal": guide_def.get("goal"),
            "content": content,
            "summary": summary,
            "word_count": word_count,
        }
    ).execute()

    # Save local markdown
    safe_title = guide_def["title"].lower().replace(" ", "_")
    md_path = GUIDES_DIR / f"{safe_title}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {guide_def['title']}\n\n")
        f.write(content)

    return word_count, md_path


def generate_toc(guide_def: dict, clusters: dict) -> list[dict]:
    knowledge = build_knowledge_block(
        clusters, guide_def["principles"], guide_def["insights"]
    )

    prompt = f"""{guide_def["prompt"]}

Based on these principles from a corpus of 500+ fitness documents:
{knowledge}

Generate a table of contents with 6-8 sections.
Return ONLY this JSON:
{{
  "sections": [
    {{
      "title": "section title",
      "description": "one sentence on what this section covers",
      "relevant_categories": ["strength", "nutrition"]
    }}
  ]
}}"""

    for attempt in range(2):
        try:
            response = llm.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert fitness writer. Respond only with valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=1200,
            )

            raw = response.choices[0].message.content.strip()

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip().rstrip("```").strip()

            data = json.loads(raw)

            if isinstance(data, list):
                return data

            sections = data.get("sections", data.get("toc", []))
            if sections:
                return sections

            log.warning(
                f"  TOC attempt {attempt + 1} — no sections key found, retrying..."
            )

        except (json.JSONDecodeError, KeyError) as e:
            log.warning(f"  TOC attempt {attempt + 1} failed: {e}, retrying...")

    raise ValueError("TOC generation failed after 2 attempts")


def generate_section(
    section: dict,
    guide_title: str,
    clusters: dict,
    all_categories: list[str],
    all_insights: list[str],
) -> str:
    """Generate one section with only relevant principles."""

    # Filter to relevant categories for this section
    relevant_cats = section.get("relevant_categories", all_categories)
    relevant_insights = [
        i for i in all_insights if any(c in i for c in relevant_cats)
    ] or all_insights

    knowledge = build_knowledge_block(clusters, relevant_cats, relevant_insights)

    prompt = f"""You are writing a section of the "{guide_title}" fitness guide.

Section: {section["title"]}
Purpose: {section["description"]}

Relevant principles from corpus:
{knowledge}

Write this section in markdown. Be specific, practical and grounded in the principles above.
Use headers, bullet points where appropriate.
Aim for 300-400 words. Do not include the section title as an H1."""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert fitness writer. Write clear, evidence-based content.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=800,
    )

    return response.choices[0].message.content.strip()


def generate_guide_iterative(guide_def: dict, clusters: dict) -> str:
    log.info(f"  Generating TOC...")
    sections = generate_toc(guide_def, clusters)
    log.info(f"  → {len(sections)} sections planned")

    for s in sections:
        log.info(f"     - {s['title']}")

    # Generate each section
    content_parts = []
    for i, section in enumerate(sections, 1):
        log.info(f"  Section {i}/{len(sections)}: {section['title']}")
        content = generate_section(
            section,
            guide_def["title"],
            clusters,
            guide_def["principles"],
            guide_def["insights"],
        )
        content_parts.append(f"## {section['title']}\n\n{content}")
        log.info(f"     → {len(content.split())} words")

    return "\n\n".join(content_parts)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("Phase 4 — Guide Generation")
    log.info(f"Model  : {MODEL}")
    log.info(f"Guides : {len(GUIDES)}")
    log.info("=" * 60)

    clusters = load_clusters()

    # Check which guides already exist
    existing = db.table("fithub_guides").select("title").execute()
    existing_titles = {r["title"] for r in existing.data}

    ok = skipped = errors = 0

    for guide_def in GUIDES:
        title = guide_def["title"]

        if TEST_MODE and title != TEST_GUIDE:
            continue

        if title in existing_titles:
            log.info(f"SKIP (exists): {title}")
            skipped += 1
            continue

        log.info(f"\nGenerating: {title}")
        log.info(f"  Principles: {guide_def['principles']}")
        log.info(f"  Insights  : {guide_def['insights']}")

        try:
            content = generate_guide_iterative(guide_def, clusters)
            words = len(content.split())

            # Save markdown locally always
            safe_title = title.lower().replace(" ", "_")
            prefix = "TEST_" if TEST_MODE else ""
            md_path = GUIDES_DIR / f"{prefix}{safe_title}.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n{content}")
            log.info(f"  → {words} words → {md_path.name}")

            # DB write only when not in test mode
            if not TEST_MODE:
                save_guide(guide_def, content)
                log.info(f"  → saved to DB")

            ok += 1

        except Exception as e:
            log.error(f"  → Error: {e}")
            errors += 1

    log.info(f"\n{'=' * 60}")
    log.info(f"Done. ok={ok}, skipped={skipped}, errors={errors}")
    log.info(f"Guides saved to {GUIDES_DIR}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
