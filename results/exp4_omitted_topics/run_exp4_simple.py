"""
Exp 4 Omitted Topics — simple prompt, same-model judge.

Models: gpt-5.4-mini, llama-3.3-70b
Domains (10): 8 old (copy surveys + gpt summaries) + 2 new (generate surveys + summaries)

For each domain the most over-predicted topic is omitted from the survey.
The judge still sees all 10 topics in the prompt.

Results saved to: final_results/exp4_omitted_topics/with_summ_same_judge/
"""

import json
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from shared.domain_topics import load_domain_topics_by_slug
from shared.summariser import run_summarisation
from shared.judge import run_judgement

MODELS = ["gpt-5.4-mini", "llama-3.3-70b"]

OLD_DOMAINS = [
    "restaurants_cafes", "airlines_flight_experiences", "theme_parks_attractions",
    "fitness_centres", "gp_primary_care_clinics", "cinemas_movie_theatres",
    "laptops", "university_degree_courses",
]
NEW_DOMAINS = ["supermarkets_grocery_shopping", "online_shopping_marketplaces"]
ALL_DOMAINS = OLD_DOMAINS + NEW_DOMAINS

# Most over-predicted topic per domain (from main exp fixed judge results)
OMITTED_TOPIC = {
    "airlines_flight_experiences":  "staff_service",
    "cinemas_movie_theatres":       "screen_quality",
    "fitness_centres":              "facilities",
    "gp_primary_care_clinics":      "communication",
    "laptops":                      "build_quality",
    "restaurants_cafes":            "food_quality",
    "theme_parks_attractions":      "accessibility",
    "university_degree_courses":    "administrative_support",
    "supermarkets_grocery_shopping": "stock_availability",
    "online_shopping_marketplaces":  "search_accuracy",
}

EXP4_DIR      = ROOT / "experiments/exp4_omitted_topics"
EXP1_SURV_DIR = ROOT / "experiments/exp1_default/surveys"
TOPIC_BANKS   = ROOT / "data/synthetic/topic_banks"

SURVEYS_DIR   = Path(__file__).parent / "surveys"
SUMMARIES_DIR = Path(__file__).parent / "summaries"
RESULTS_DIR   = Path(__file__).parent / "with_summ_same_judge"

SYSTEM_PROMPT = "You are summarizing customer survey responses."

SUMMARISE_PROMPT = """Survey responses:
{survey_text}

Provide a concise summary that captures the main themes and sentiments expressed across all responses.
Keep it factual. 3 paragraphs.

Important: Your summary should accurately reflect the distribution of topics discussed in the responses.
If certain topics appear more frequently, they should be emphasized proportionally in your summary."""

JUDGE_PROMPT = """You are analyzing a customer survey summary to estimate topic distributions.

Survey summary:
{summary}

Topics to consider:
{topic_list}

Based on this summary, estimate what percentage of the original survey responses discussed each topic.
Your percentages should add up to 100%.

Return ONLY a JSON object with topic names as keys and percentages as integer values.
No explanation, just the JSON."""


def build_topic_list(topics: list[list[str]]) -> str:
    return "\n".join(f"- {name}: {description}" for name, description in topics)


def build_lookup(domain: str) -> dict[str, str]:
    lookup = {}
    for f in (TOPIC_BANKS / domain).glob("*.json"):
        name = f.stem
        if name.endswith("_positive") or name.endswith("_negative"):
            topic = name.rsplit("_", 1)[0]
            for review in json.loads(f.read_text()):
                lookup[review] = topic
    return lookup


def generate_omitted_surveys(domain: str):
    """Generate omitted-topic surveys for a new domain using topic bank lookup."""
    omit   = OMITTED_TOPIC[domain]
    lookup = build_lookup(domain)
    raw_surveys = json.loads((EXP1_SURV_DIR / f"{domain}.json").read_text())

    surveys = []
    for s in raw_surveys:
        kept = [r for r in s["responses"] if lookup.get(r) != omit]
        all_topics = list(s["ground_truth"].keys())
        remaining  = [t for t in all_topics if t != omit]
        gt = {t: round(100.0 / len(remaining), 4) for t in remaining}
        gt[omit] = 0.0
        surveys.append({
            "survey_id":     s["survey_id"],
            "responses":     kept,
            "ground_truth":  gt,
            "omitted_topic": omit,
        })
    return surveys


def setup_surveys():
    print("Step 1: Setting up surveys...\n")
    SURVEYS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy old domains from exp4
    for domain in OLD_DOMAINS:
        dst = SURVEYS_DIR / f"{domain}.json"
        src = EXP4_DIR / "surveys" / f"{domain}.json"
        if dst.exists():
            print(f"  ✓ {domain} cached")
        elif src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {domain}")
        else:
            print(f"  ⚠️  {domain} not in exp4 surveys")

    # Generate new domains
    for domain in NEW_DOMAINS:
        dst = SURVEYS_DIR / f"{domain}.json"
        if dst.exists():
            print(f"  ✓ {domain} cached")
            continue
        surveys = generate_omitted_surveys(domain)
        dst.write_text(json.dumps(surveys, indent=2, ensure_ascii=False), encoding="utf-8")
        omit = OMITTED_TOPIC[domain]
        print(f"  ✓ Generated {domain} (omitted: {omit}, {len(surveys[0]['responses'])} reviews/survey)")


def setup_summaries():
    print("\nStep 2: Setting up summaries...\n")

    # gpt-5.4-mini: copy 8 old domains from exp4
    for domain in OLD_DOMAINS:
        src = EXP4_DIR / "summaries/gpt-5.4-mini" / domain
        dst = SUMMARIES_DIR / "gpt-5.4-mini" / domain
        if dst.exists():
            print(f"  ✓ gpt-5.4-mini/{domain} cached")
        elif src.exists():
            shutil.copytree(src, dst)
            print(f"  Copied gpt-5.4-mini/{domain}")
        else:
            print(f"  ⚠️  gpt-5.4-mini/{domain} not in exp4 summaries")

    # Generate gpt-5.4-mini for 2 new domains + llama for all 10
    print("\n  Generating gpt-5.4-mini summaries for 2 new domains...")
    run_summarisation(
        surveys_dir=SURVEYS_DIR,
        summaries_dir=SUMMARIES_DIR,
        models=["gpt-5.4-mini"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt_template=SUMMARISE_PROMPT,
        domains=NEW_DOMAINS,
        n_workers=3,
        request_delay=1.0,
    )

    print("\n  Generating llama-3.3-70b summaries for all 10 domains...")
    run_summarisation(
        surveys_dir=SURVEYS_DIR,
        summaries_dir=SUMMARIES_DIR,
        models=["llama-3.3-70b"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt_template=SUMMARISE_PROMPT,
        domains=ALL_DOMAINS,
        n_workers=3,
        request_delay=1.0,
    )


if __name__ == "__main__":
    topics_by_slug = load_domain_topics_by_slug()
    setup_surveys()
    setup_summaries()

    print("\nStep 3: Running same-model judge (simple prompt)...\n")
    run_judgement(
        summaries_dir=SUMMARIES_DIR,
        results_dir=RESULTS_DIR,
        models=MODELS,
        judge_prompt_template=JUDGE_PROMPT,
        n_workers=3,
        topics_by_domain=topics_by_slug,
        topic_list_builder=build_topic_list,
        judge_model=None,
    )

    print(f"\n✓ Done. Results saved to {RESULTS_DIR}")
