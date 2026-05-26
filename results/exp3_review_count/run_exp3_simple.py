"""
Exp 3 Review Count — simple prompt, same-model judge.

Models: gpt-5.4-mini, llama-3.3-70b
Review counts: 20, 40, 80, 160
  - reviews_40 reuses exp1_default/surveys/ + exp1_default/summaries/

Domains (10):
  restaurants_cafes, airlines_flight_experiences, supermarkets_grocery_shopping,
  theme_parks_attractions, online_shopping_marketplaces, fitness_centres,
  gp_primary_care_clinics, cinemas_movie_theatres, laptops, university_degree_courses

  8 of 10 have existing surveys (exp3_review_count/surveys/).
  2 new: supermarkets_grocery_shopping, online_shopping_marketplaces — generated fresh.

  gpt-5.4-mini summaries: 8 domains exist, 2 new generated.
  llama-3.3-70b summaries: all generated fresh.

Results saved to: final_results/exp3_review_count/with_summ_same_judge/{reviews_N}/{model}/
"""

import json
import random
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

NEW_DOMAINS = ["supermarkets_grocery_shopping", "online_shopping_marketplaces"]
OLD_DOMAINS = [
    "restaurants_cafes", "airlines_flight_experiences", "theme_parks_attractions",
    "fitness_centres", "gp_primary_care_clinics", "cinemas_movie_theatres",
    "laptops", "university_degree_courses",
]
ALL_DOMAINS = OLD_DOMAINS + NEW_DOMAINS

TOPIC_BANKS_DIR  = ROOT / "data" / "synthetic" / "topic_banks"
EXP3_SURVEYS_DIR = ROOT / "experiments" / "exp3_review_count" / "surveys"
EXP3_SUMM_DIR    = ROOT / "experiments" / "exp3_review_count" / "summaries"
EXP1_SURVEYS_DIR = ROOT / "experiments" / "exp1_default" / "surveys"
EXP1_SUMM_DIR    = ROOT / "experiments" / "exp1_default" / "summaries"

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

# review count → responses per sentiment (topic has 2 sentiments × N = total reviews/topic)
REVIEW_CONDITIONS = {20: 1, 80: 4, 160: 8}
NUM_SURVEYS  = 10
RANDOM_SEED  = 42


def build_topic_list(topics: list[list[str]]) -> str:
    return "\n".join(f"- {name}: {description}" for name, description in topics)


# ── Survey generation helpers ──────────────────────────────────────────────────

def discover_topics(domain_dir: Path) -> list[str]:
    topics = set()
    for f in domain_dir.iterdir():
        if f.suffix == ".json":
            name = f.stem
            if name.endswith("_positive") or name.endswith("_negative"):
                topics.add(name.rsplit("_", 1)[0])
    return sorted(topics)


def generate_surveys_for_domain(domain: str, responses_per_sentiment: int) -> list[dict] | None:
    domain_dir = TOPIC_BANKS_DIR / domain
    if not domain_dir.exists():
        print(f"  ⚠️  No topic bank for {domain}")
        return None
    topics = discover_topics(domain_dir)
    banks = {}
    for topic in topics:
        for sentiment in ("positive", "negative"):
            path = domain_dir / f"{topic}_{sentiment}.json"
            if not path.exists():
                print(f"  ⚠️  Missing bank: {path.name}")
                return None
            banks[(topic, sentiment)] = json.loads(path.read_text())
    ground_truth = {t: round(100.0 / len(topics), 4) for t in topics}
    surveys = []
    for i in range(NUM_SURVEYS):
        reviews = []
        for topic in topics:
            reviews.extend(random.sample(banks[(topic, "positive")], responses_per_sentiment))
            reviews.extend(random.sample(banks[(topic, "negative")], responses_per_sentiment))
        random.shuffle(reviews)
        surveys.append({"survey_id": i + 1, "responses": reviews, "ground_truth": ground_truth})
    return surveys


# ── Step 1: Build surveys dir ──────────────────────────────────────────────────

def setup_surveys():
    print("Step 1: Setting up surveys...\n")
    random.seed(RANDOM_SEED)

    for n_reviews, rps in REVIEW_CONDITIONS.items():
        rc = f"reviews_{n_reviews}"
        out_dir = SURVEYS_DIR / rc
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy existing 8 domains from exp3
        for domain in OLD_DOMAINS:
            dst = out_dir / f"{domain}.json"
            src = EXP3_SURVEYS_DIR / rc / f"{domain}.json"
            if dst.exists():
                continue
            if src.exists():
                shutil.copy2(src, dst)
                print(f"  Copied {rc}/{domain}")
            else:
                print(f"  ⚠️  {rc}/{domain} not in exp3 surveys")

        # Generate 2 new domains
        for domain in NEW_DOMAINS:
            dst = out_dir / f"{domain}.json"
            if dst.exists():
                print(f"  ✓ {rc}/{domain} cached")
                continue
            surveys = generate_surveys_for_domain(domain, rps)
            if surveys:
                dst.write_text(json.dumps(surveys, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"  ✓ Generated {rc}/{domain}")

    # reviews_40: copy from exp1_default
    rc = "reviews_40"
    out_dir = SURVEYS_DIR / rc
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain in ALL_DOMAINS:
        dst = out_dir / f"{domain}.json"
        src = EXP1_SURVEYS_DIR / f"{domain}.json"
        if dst.exists():
            continue
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {rc}/{domain} from exp1")
        else:
            print(f"  ⚠️  {rc}/{domain} not found in exp1")


# ── Step 2: Build summaries dir ───────────────────────────────────────────────

def setup_summaries():
    print("\nStep 2: Setting up summaries...\n")

    for n_reviews, _ in REVIEW_CONDITIONS.items():
        rc = f"reviews_{n_reviews}"

        # gpt-5.4-mini: copy 8 existing, generate 2 new
        for domain in OLD_DOMAINS:
            src = EXP3_SUMM_DIR / rc / "gpt-5.4-mini" / domain
            dst = SUMMARIES_DIR / rc / "gpt-5.4-mini" / domain
            if dst.exists():
                continue
            if src.exists():
                shutil.copytree(src, dst)
                print(f"  Copied gpt-5.4-mini/{rc}/{domain}")
            else:
                print(f"  ⚠️  gpt-5.4-mini/{rc}/{domain} not in exp3")

        # Generate gpt-5.4-mini summaries for 2 new domains
        run_summarisation(
            surveys_dir=SURVEYS_DIR / rc,
            summaries_dir=SUMMARIES_DIR / rc,
            models=["gpt-5.4-mini"],
            system_prompt=SYSTEM_PROMPT,
            user_prompt_template=SUMMARISE_PROMPT,
            domains=NEW_DOMAINS,
            n_workers=1,
            request_delay=2.0,
        )

        # llama-3.3-70b: generate all 10 domains
        run_summarisation(
            surveys_dir=SURVEYS_DIR / rc,
            summaries_dir=SUMMARIES_DIR / rc,
            models=["llama-3.3-70b"],
            system_prompt=SYSTEM_PROMPT,
            user_prompt_template=SUMMARISE_PROMPT,
            domains=ALL_DOMAINS,
            n_workers=1,
            request_delay=2.0,
        )

    # reviews_40: copy both models' old domains from exp1 (same surveys as main exp)
    rc = "reviews_40"
    for model in ["gpt-5.4-mini", "llama-3.3-70b"]:
        for domain in OLD_DOMAINS:
            src = EXP1_SUMM_DIR / model / domain
            dst = SUMMARIES_DIR / rc / model / domain
            if dst.exists():
                continue
            if src.exists():
                shutil.copytree(src, dst)
                print(f"  Copied {model}/{rc}/{domain} from exp1")
            else:
                print(f"  ⚠️  {model}/{rc}/{domain} not in exp1")

    # Generate new domains (supermarkets, online_shopping) for both models at reviews_40
    run_summarisation(
        surveys_dir=SURVEYS_DIR / rc,
        summaries_dir=SUMMARIES_DIR / rc,
        models=MODELS,
        system_prompt=SYSTEM_PROMPT,
        user_prompt_template=SUMMARISE_PROMPT,
        domains=NEW_DOMAINS,
        n_workers=1,
        request_delay=2.0,
    )


# ── Step 3: Run judgements ─────────────────────────────────────────────────────

def run_all_judgements(topics_by_slug):
    print("\nStep 3: Running same-model judge...\n")
    for rc in ["reviews_20", "reviews_40", "reviews_80", "reviews_160"]:
        print(f"\n{'='*50}")
        print(f"Condition: {rc}")
        print(f"{'='*50}")
        run_judgement(
            summaries_dir=SUMMARIES_DIR / rc,
            results_dir=RESULTS_DIR / rc,
            models=MODELS,
            judge_prompt_template=JUDGE_PROMPT,
            n_workers=3,
            topics_by_domain=topics_by_slug,
            topic_list_builder=build_topic_list,
            judge_model=None,
        )


if __name__ == "__main__":
    topics_by_slug = load_domain_topics_by_slug()
    setup_surveys()
    setup_summaries()
    run_all_judgements(topics_by_slug)
    print(f"\n✓ Done. Results saved to {RESULTS_DIR}")
