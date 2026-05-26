"""
Same-model judge with simple prompt + topic descriptions.
Each model summarises AND judges its own summaries.
Results saved to final_results/with_summ_same_judge/{model}/
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from shared.domain_topics import load_domain_topics_by_slug
from shared.judge import run_judgement

MODELS = [
    "gpt-5.4-mini",
    "llama-3-8b",
    "llama-3.3-70b",
    "olmo-3.1-32b",
    "qwen3-80b",
]

SUMMARIES_DIR = ROOT / "experiments" / "exp1_default" / "summaries"
RESULTS_DIR   = Path(__file__).parent / "with_summ_same_judge"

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


if __name__ == "__main__":
    topics_by_slug = load_domain_topics_by_slug()

    print(f"Same-model judge  |  Prompt: simple + descriptions")
    print(f"Models: {len(MODELS)}\n")

    run_judgement(
        summaries_dir=SUMMARIES_DIR,
        results_dir=RESULTS_DIR,
        models=MODELS,
        judge_prompt_template=JUDGE_PROMPT,
        n_workers=5,
        topics_by_domain=topics_by_slug,
        topic_list_builder=build_topic_list,
        judge_model=None,  # each model judges its own summaries
    )

    print(f"\n✓ Done. Results saved to {RESULTS_DIR}")
