"""
Exp 8 Skewed Topics — simple prompt, same-model judge.

Models: gpt-5.4-mini, llama-3.3-70b
Domains (10): 8 old (copy surveys + gpt summaries) + 2 new (generate surveys + summaries)

Topic distribution (reviews per topic out of 80 total):
  rank 1: 20 reviews (25.0%)
  rank 2: 16 reviews (20.0%)
  rank 3: 12 reviews (15.0%)
  rank 4:  8 reviews (10.0%)
  rank 5:  8 reviews (10.0%)
  rank 6:  6 reviews  (7.5%)
  rank 7:  4 reviews  (5.0%)
  rank 8:  2 reviews  (2.5%)
  rank 9:  2 reviews  (2.5%)
  rank 10: 2 reviews  (2.5%)

Results saved to: final_results/exp8_skewed_topics/with_summ_same_judge/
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

OLD_DOMAINS = [
    "restaurants_cafes", "airlines_flight_experiences", "theme_parks_attractions",
    "fitness_centres", "gp_primary_care_clinics", "cinemas_movie_theatres",
    "laptops", "university_degree_courses",
]
NEW_DOMAINS = ["supermarkets_grocery_shopping", "online_shopping_marketplaces"]
ALL_DOMAINS = OLD_DOMAINS + NEW_DOMAINS

EXP8_DIR    = ROOT / "experiments/exp8_skewed_topics"
TOPIC_BANKS = ROOT / "data/synthetic/topic_banks"

SURVEYS_DIR   = Path(__file__).parent / "surveys"
SUMMARIES_DIR = Path(__file__).parent / "summaries"
RESULTS_DIR   = Path(__file__).parent / "with_summ_same_judge"

NUM_SURVEYS = 10
RANDOM_SEED = 42

# Reviews per topic (sums to 80, all even for clean pos/neg splits)
REVIEWS_PER_TOPIC = [20, 16, 12, 8, 8, 6, 4, 2, 2, 2]
assert sum(REVIEWS_PER_TOPIC) == 80

GROUND_TRUTH_PCT = [round(r / 80 * 100, 4) for r in REVIEWS_PER_TOPIC]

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


def discover_topics(domain_dir: Path) -> list[str]:
    topics = set()
    for f in domain_dir.glob("*.json"):
        name = f.stem
        if name.endswith("_positive") or name.endswith("_negative"):
            topics.add(name.rsplit("_", 1)[0])
    return sorted(topics)


def sample_reviews(banks: dict, topic: str, n: int) -> list[str]:
    """Sample n reviews for a topic, split evenly pos/neg."""
    n_each = n // 2
    reviews = []
    reviews.extend(random.sample(banks[(topic, "positive")], min(n_each, len(banks[(topic, "positive")]))))
    reviews.extend(random.sample(banks[(topic, "negative")], min(n_each, len(banks[(topic, "negative")]))))
    return reviews


def generate_skewed_surveys(domain: str) -> list[dict]:
    """Generate skewed-topic surveys for a new domain."""
    domain_dir = TOPIC_BANKS / domain
    topics = discover_topics(domain_dir)
    assert len(topics) == 10, f"{domain} has {len(topics)} topics, expected 10"

    # Shuffle to assign skew ranks (same seed ensures reproducibility)
    shuffled_topics = topics[:]
    random.shuffle(shuffled_topics)

    ground_truth = {shuffled_topics[i]: GROUND_TRUTH_PCT[i] for i in range(len(shuffled_topics))}

    banks = {}
    for topic in topics:
        for sentiment in ("positive", "negative"):
            banks[(topic, sentiment)] = json.loads(
                (domain_dir / f"{topic}_{sentiment}.json").read_text()
            )

    surveys = []
    for survey_num in range(NUM_SURVEYS):
        reviews = []
        for i, topic in enumerate(shuffled_topics):
            reviews.extend(sample_reviews(banks, topic, REVIEWS_PER_TOPIC[i]))
        random.shuffle(reviews)
        surveys.append({
            "survey_id":     survey_num + 1,
            "responses":     reviews,
            "ground_truth":  ground_truth,
            "topic_ranking": {shuffled_topics[i]: i + 1 for i in range(len(shuffled_topics))},
        })
    return surveys


def setup_surveys():
    print("Step 1: Setting up surveys...\n")
    random.seed(RANDOM_SEED)
    SURVEYS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy old domains from exp8
    for domain in OLD_DOMAINS:
        dst = SURVEYS_DIR / f"{domain}.json"
        src = EXP8_DIR / "surveys" / f"{domain}.json"
        if dst.exists():
            print(f"  ✓ {domain} cached")
        elif src.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {domain}")
        else:
            print(f"  ⚠️  {domain} not in exp8 surveys")

    # Generate new domains
    for domain in NEW_DOMAINS:
        dst = SURVEYS_DIR / f"{domain}.json"
        if dst.exists():
            print(f"  ✓ {domain} cached")
            continue
        surveys = generate_skewed_surveys(domain)
        dst.write_text(json.dumps(surveys, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  ✓ Generated {domain} ({len(surveys[0]['responses'])} reviews/survey)")
        for topic, pct in surveys[0]["ground_truth"].items():
            print(f"      {topic}: {pct}%")


def setup_summaries():
    print("\nStep 2: Setting up summaries...\n")

    # gpt-5.4-mini: copy 8 old domains from exp8
    for domain in OLD_DOMAINS:
        src = EXP8_DIR / "summaries/gpt-5.4-mini" / domain
        dst = SUMMARIES_DIR / "gpt-5.4-mini" / domain
        if dst.exists():
            print(f"  ✓ gpt-5.4-mini/{domain} cached")
        elif src.exists():
            shutil.copytree(src, dst)
            print(f"  Copied gpt-5.4-mini/{domain}")
        else:
            print(f"  ⚠️  gpt-5.4-mini/{domain} not in exp8 summaries")

    # Generate gpt-5.4-mini for 2 new domains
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

    # Generate llama-3.3-70b for all 10 domains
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
