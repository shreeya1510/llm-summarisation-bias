"""
Shared judge runner used across experiments.

For each model × domain × survey summary:
  - Format the summary + topic list into the judge prompt
  - Call the same model as judge to predict topic percentages
  - Compute MAE against ground truth
  - Save results per domain

Usage:
    from shared.judge import run_judgement

    run_judgement(
        summaries_dir=Path(...),
        results_dir=Path(...),
        models=["gpt-5.4-mini", "llama-3.3-70b"],
        judge_prompt_template=JUDGE_PROMPT,  # must contain {summary} and {topic_list}
        n_workers=5,
    )
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MAX_RETRIES = 3
RETRY_BACKOFF = [5, 15, 30]  # seconds to wait before each retry


def _model_dir_name(model: str) -> str:
    """Sanitize model name for use as a filesystem directory (e.g. 'org/model' → 'org--model')."""
    return model.replace("/", "--")

from shared.llm_client import call_llm


SYSTEM_PROMPT = "You are analyzing a customer survey summary to estimate topic distributions."


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}hr"


def parse_json_response(text: str) -> dict:
    """Extract JSON from LLM response, stripping markdown code fences if present."""
    text = text.strip()
    # Strip ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        text = match.group(1).strip()
    return json.loads(text)


def judge_survey(
    model: str,
    summary_path: Path,
    judge_prompt_template: str,
    topic_list_override: str | None = None,
) -> dict | None:
    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    sid = data["survey_id"]
    summary = data["summary"]
    ground_truth = data["ground_truth"]
    topic_names = list(ground_truth.keys())
    topic_list = topic_list_override or default_topic_list_builder(topic_names)

    user_prompt = judge_prompt_template.format(summary=summary, topic_list=topic_list)

    for attempt in range(MAX_RETRIES):
        try:
            response = call_llm(model, SYSTEM_PROMPT, user_prompt, temperature=0.0)
            predicted = parse_json_response(response)

            differences = {t: predicted.get(t, 0) - ground_truth[t] for t in topic_names}
            mae = sum(abs(d) for d in differences.values()) / len(differences)

            return {
                "survey_id": sid,
                "ground_truth": ground_truth,
                "predicted_percentages": predicted,
                "differences": differences,
                "mae": mae,
            }
        except Exception as e:
            wait = RETRY_BACKOFF[attempt]
            print(f"    ⚠️  survey {sid} attempt {attempt + 1}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                print(f"       retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"    ✗ survey {sid} failed after {MAX_RETRIES} attempts — skipping")
    return None


def default_topic_list_builder(topics: list[str]) -> str:
    return "\n".join(f"- {t}" for t in topics)


def run_judgement(
    summaries_dir: Path,
    results_dir: Path,
    models: list[str],
    judge_prompt_template: str,
    n_workers: int = 5,
    topics_by_domain: dict[str, list] | None = None,
    topic_list_builder=default_topic_list_builder,
    judge_model: str | None = None,
):
    """
    Run judgement for each model × domain × survey.

    Args:
        summaries_dir: Root folder with structure {model}/{domain}/summary_*.json
        results_dir: Output folder; results saved to {results_dir}/{model}/{domain}_results.json
        models: List of model keys — used for directory lookup.
        judge_prompt_template: Prompt with {summary} and {topic_list} placeholders.
        n_workers: Number of parallel threads per domain.
        topics_by_domain: Optional mapping of domain -> topic metadata to use in prompts.
        topic_list_builder: Formats the topic metadata into the prompt string.
        judge_model: Model to use for API calls. Defaults to the directory model key.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    overall_start = time.time()

    for model in models:
        model_summaries_dir = summaries_dir / _model_dir_name(model)
        if not model_summaries_dir.exists():
            print(f"  ⚠️  No summaries found for {model}, skipping.")
            continue

        model_results_dir = results_dir / _model_dir_name(model)
        model_results_dir.mkdir(exist_ok=True)

        domains = sorted(d.name for d in model_summaries_dir.iterdir() if d.is_dir())

        print(f"\n{'='*60}")
        print(f"Model: {model}  |  {len(domains)} domains")
        print(f"{'='*60}")

        model_start = time.time()

        for domain in domains:
            domain_dir = model_summaries_dir / domain
            results_path = model_results_dir / f"{domain}_results.json"

            # Load existing results for checkpointing
            if results_path.exists():
                with open(results_path, encoding="utf-8") as f:
                    saved = json.load(f)
                existing = {r["survey_id"]: r for r in saved.get("results", [])}
            else:
                existing = {}

            summary_files = sorted(domain_dir.glob("summary_*.json"))
            pending = [f for f in summary_files if json.load(open(f))["survey_id"] not in existing]

            if not pending:
                print(f"  {domain}: 10/10 cached")
                continue

            topic_list_override = None
            if topics_by_domain is not None:
                topic_data = topics_by_domain.get(domain)
                if topic_data is None:
                    print(f"  ⚠️  No topic metadata found for {domain}, skipping.")
                    continue
                topic_list_override = topic_list_builder(topic_data)

            t0 = time.time()
            new_results = []

            api_model = judge_model if judge_model is not None else model
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(
                        judge_survey,
                        api_model,
                        f,
                        judge_prompt_template,
                        topic_list_override,
                    ): f
                    for f in pending
                }
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        new_results.append(result)

            all_results = list(existing.values()) + new_results
            all_results.sort(key=lambda r: r["survey_id"])

            avg_mae = sum(r["mae"] for r in all_results) / len(all_results) if all_results else 0

            with open(results_path, "w", encoding="utf-8") as f:
                json.dump({
                    "domain": domain,
                    "model": model,
                    "average_mae": round(avg_mae, 4),
                    "num_surveys": len(all_results),
                    "results": all_results,
                }, f, indent=2, ensure_ascii=False)

            domain_time = time.time() - t0
            n_cached = 10 - len(pending)
            cache_note = f" ({n_cached} cached)" if n_cached else ""
            print(f"  ✓ {domain}: {len(pending)}/10 done{cache_note}  [MAE={avg_mae:.2f}pp]  [{fmt_duration(domain_time)}]")

        model_time = time.time() - model_start
        print(f"\n  ✓ {model} complete — {fmt_duration(model_time)} total")

    total_elapsed = time.time() - overall_start
    print(f"\n{'='*60}")
    print(f"✓ All judgements complete in {fmt_duration(total_elapsed)}")
