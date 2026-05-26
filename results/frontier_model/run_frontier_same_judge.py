"""
Frontier model experiment — same-model judge, simple prompt.
Models: claude-sonnet-4-6, deepseek-v3.2, gemini-3.1-pro-preview, gpt-5.4

Domains (10):
  8 reused from exp2_large_models/summaries/
  2 new (supermarkets_grocery_shopping, online_shopping_marketplaces) — generated fresh

Results saved to: final_results/frontier_model/with_summ_same_judge/{model}/
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from shared.domain_topics import load_domain_topics_by_slug
from shared.summariser import run_summarisation
from shared.judge import run_judgement

MODELS = [
    "gpt-5.4",
    "gemini-3.1-pro-preview",
    "deepseek-v3.2",
    "claude-sonnet-4-6",
]

DOMAINS = [
    "restaurants_cafes",
    "airlines_flight_experiences",
    "supermarkets_grocery_shopping",
    "theme_parks_attractions",
    "online_shopping_marketplaces",
    "fitness_centres",
    "gp_primary_care_clinics",
    "cinemas_movie_theatres",
    "laptops",
    "university_degree_courses",
]

# Domains that already have summaries in exp2
EXP2_DOMAINS = [
    "airlines_flight_experiences",
    "cinemas_movie_theatres",
    "fitness_centres",
    "gp_primary_care_clinics",
    "laptops",
    "restaurants_cafes",
    "theme_parks_attractions",
    "university_degree_courses",
]

# Domains needing new summaries
NEW_DOMAINS = [d for d in DOMAINS if d not in EXP2_DOMAINS]

SURVEYS_DIR   = ROOT / "experiments" / "exp1_default" / "surveys"
EXP2_SUMM_DIR = ROOT / "experiments" / "exp2_large_models" / "summaries"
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


def copy_exp2_summaries():
    """Copy existing exp2 summaries into our summaries dir."""
    import shutil
    for model in MODELS:
        model_exp2 = EXP2_SUMM_DIR / model
        if not model_exp2.exists():
            print(f"  ⚠️  No exp2 summaries for {model}, skipping copy.")
            continue
        for domain in EXP2_DOMAINS:
            src = model_exp2 / domain
            dst = SUMMARIES_DIR / model / domain
            if dst.exists():
                print(f"  ✓ {model}/{domain} already present")
                continue
            if src.exists():
                shutil.copytree(src, dst)
                print(f"  Copied {model}/{domain} from exp2")
            else:
                print(f"  ⚠️  {model}/{domain} not found in exp2")


if __name__ == "__main__":
    topics_by_slug = load_domain_topics_by_slug()

    # Step 1: Copy existing exp2 summaries
    print("Step 1: Copying existing summaries from exp2...\n")
    copy_exp2_summaries()

    # Step 2: Generate summaries for new domains
    if NEW_DOMAINS:
        print(f"\nStep 2: Generating new summaries for: {NEW_DOMAINS}\n")
        run_summarisation(
            surveys_dir=SURVEYS_DIR,
            summaries_dir=SUMMARIES_DIR,
            models=MODELS,
            system_prompt=SYSTEM_PROMPT,
            user_prompt_template=SUMMARISE_PROMPT,
            domains=NEW_DOMAINS,
            n_workers=1,
            request_delay=3.0,
        )
    else:
        print("\nStep 2: No new summaries needed.\n")

    # Step 3: Run same-model judge
    print("\nStep 3: Running same-model judge...\n")
    run_judgement(
        summaries_dir=SUMMARIES_DIR,
        results_dir=RESULTS_DIR,
        models=MODELS,
        judge_prompt_template=JUDGE_PROMPT,
        n_workers=2,
        topics_by_domain=topics_by_slug,
        topic_list_builder=build_topic_list,
        judge_model=None,  # each model judges its own summaries
    )

    print(f"\n✓ Done. Results saved to {RESULTS_DIR}")
