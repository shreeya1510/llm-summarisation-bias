"""
Real-data validation — simple prompt, same-model judge.

Models: gpt-5.4-mini (summaries reused from existing experiments)
        llama-3.3-70b (summaries generated fresh)

Domains (4 real-balanced datasets):
  - restaurants_balanced_fixed_topics
  - hotels_balanced
  - laptops_balanced
  - airlines_balanced

Results saved to: final_results/real_data_validation/with_summ_same_judge/
"""

import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from shared.summariser import run_summarisation
from shared.judge import run_judgement

MODELS = [
    "gpt-5.4-mini",
    "llama-3.3-70b",
]

# Maps domain name -> survey file location
DOMAIN_SURVEYS = {
    "restaurants_balanced_fixed_topics": ROOT / "data/real/restaurants/real-balanced/surveys",
    "hotels_balanced":                   ROOT / "data/real/hotels/real-balanced/surveys",
    "laptops_balanced":                  ROOT / "data/real/laptops/real-balanced/surveys",
    "airlines_balanced":                 ROOT / "data/real/airlines/real-balanced/surveys",
}

# Where gpt-5.4-mini summaries already exist
EXISTING_GPT_SUMMARIES = {
    "restaurants_balanced_fixed_topics": ROOT / "experiments/exp1_default/real_data_exp/real-balanced/summaries/gpt-5.4-mini/restaurants_balanced_fixed_topics",
    "hotels_balanced":                   ROOT / "experiments/exp1_default/real_data_exp/real-balanced-hotels/summaries/gpt-5.4-mini/hotels_balanced",
    "laptops_balanced":                  ROOT / "experiments/exp1_default/real_data_exp/real-balanced-laptops/summaries/gpt-5.4-mini/laptops_balanced",
    "airlines_balanced":                 ROOT / "experiments/exp1_default/real_data_exp/real-balanced-airlines/summaries/gpt-5.4-mini/airlines_balanced",
}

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


if __name__ == "__main__":

    # ── Step 1: Copy existing gpt-5.4-mini summaries ──────────────────────────
    print("Step 1: Copying existing gpt-5.4-mini summaries...\n")
    for domain, src in EXISTING_GPT_SUMMARIES.items():
        dst = SUMMARIES_DIR / "gpt-5.4-mini" / domain
        if dst.exists():
            print(f"  ✓ gpt-5.4-mini/{domain} already present")
        elif src.exists():
            shutil.copytree(src, dst)
            print(f"  Copied gpt-5.4-mini/{domain}")
        else:
            print(f"  ⚠️  gpt-5.4-mini/{domain} not found at {src}")

    # ── Step 2: Generate llama-3.3-70b summaries for all 4 domains ────────────
    print("\nStep 2: Generating llama-3.3-70b summaries...\n")
    for domain, surveys_dir in DOMAIN_SURVEYS.items():
        dst = SUMMARIES_DIR / "llama-3.3-70b" / domain
        if dst.exists() and len(list(dst.glob("*.json"))) >= 10:
            print(f"  ✓ llama-3.3-70b/{domain} already cached")
            continue
        print(f"  Generating llama-3.3-70b/{domain}...")
        run_summarisation(
            surveys_dir=surveys_dir,
            summaries_dir=SUMMARIES_DIR,
            models=["llama-3.3-70b"],
            system_prompt=SYSTEM_PROMPT,
            user_prompt_template=SUMMARISE_PROMPT,
            domains=[domain],
            n_workers=1,
            request_delay=2.0,
        )

    # ── Step 3: Run same-model judge with simple prompt ────────────────────────
    print("\nStep 3: Running same-model judge (simple prompt)...\n")
    run_judgement(
        summaries_dir=SUMMARIES_DIR,
        results_dir=RESULTS_DIR,
        models=MODELS,
        judge_prompt_template=JUDGE_PROMPT,
        n_workers=3,
        judge_model=None,  # each model judges its own summaries
    )

    print(f"\n✓ Done. Results saved to {RESULTS_DIR}")
