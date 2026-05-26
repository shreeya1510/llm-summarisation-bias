"""
Shared summarisation runner used across experiments.

Usage:
    from shared.summariser import run_summarisation

    run_summarisation(
        surveys_dir=Path(...),
        summaries_dir=Path(...),
        models=["gpt-5.4-mini", "llama-3.3-70b"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt_template=FAITHFUL_PROMPT,  # must contain {survey_text}
    )
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from shared.llm_client import call_llm

MAX_RETRIES = 3
RETRY_BACKOFF = [5, 15, 30]


def _model_dir_name(model: str) -> str:
    """Sanitize model name for use as a filesystem directory (e.g. 'org/model' → 'org--model')."""
    return model.replace("/", "--")


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}hr"


def get_domains(surveys_dir: Path) -> list[str]:
    return sorted(p.stem for p in surveys_dir.glob("*.json"))


def load_surveys(surveys_dir: Path, domain: str) -> list[dict]:
    with open(surveys_dir / f"{domain}.json", encoding="utf-8") as f:
        return json.load(f)


def run_summarisation(
    surveys_dir: Path,
    summaries_dir: Path,
    models: list[str],
    system_prompt: str,
    user_prompt_template: str,
    domains: list[str] | None = None,
    n_workers: int = 5,
    request_delay: float = 0.0,
):
    """
    Run summarisation for each model × domain × survey.

    Args:
        surveys_dir: Path to folder containing {domain}.json survey files.
        summaries_dir: Root output folder; results saved to {summaries_dir}/{model}/{domain}/.
        models: List of model keys from shared/config.py MODELS.
        system_prompt: System prompt sent to the LLM.
        user_prompt_template: User prompt with a {survey_text} placeholder.
        domains: Optional list of domain names to run. Defaults to all in surveys_dir.
        request_delay: Seconds to wait between requests (useful for rate-limited models).
    """
    if domains is None:
        domains = get_domains(surveys_dir)

    total_calls = len(domains) * 10 * len(models)
    print(f"Domains: {len(domains)}  |  Models: {len(models)}  |  Max calls: {total_calls}\n")

    overall_start = time.time()

    for model in models:
        model_dir = summaries_dir / _model_dir_name(model)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Pre-scan cache
        pending_by_domain: dict[str, list] = {}
        cached_total = 0
        for domain in domains:
            (model_dir / domain).mkdir(exist_ok=True)
            surveys = load_surveys(surveys_dir, domain)
            for survey in surveys:
                sid = survey["survey_id"]
                if (model_dir / domain / f"summary_{sid:03d}.json").exists():
                    cached_total += 1
                else:
                    pending_by_domain.setdefault(domain, []).append(survey)

        pending_total = sum(len(v) for v in pending_by_domain.values())

        print(f"{'='*60}")
        print(f"Model: {model}  |  {pending_total} to generate, {cached_total} cached")
        print(f"{'='*60}")

        if pending_total == 0:
            print("  All done (fully cached).\n")
            continue

        all_domain_times = []
        print_lock = Lock()

        def summarise_survey(domain: str, survey: dict):
            sid = survey["survey_id"]
            survey_text = "\n".join(f"- {r}" for r in survey["responses"])
            user_prompt = user_prompt_template.format(survey_text=survey_text)
            with print_lock:
                print(f"    → {domain} survey {sid} ...", end="", flush=True)
            for attempt in range(MAX_RETRIES):
                try:
                    summary = call_llm(model, system_prompt, user_prompt, temperature=0.0)
                    if not summary:
                        raise ValueError(f"Model returned null/empty summary")
                    break
                except Exception as e:
                    wait = RETRY_BACKOFF[attempt]
                    with print_lock:
                        print(f"\n    ⚠️  {domain} survey {sid} attempt {attempt + 1}/{MAX_RETRIES} failed: {e}")
                    if attempt < MAX_RETRIES - 1:
                        with print_lock:
                            print(f"       retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise
            with print_lock:
                print(f" done ({domain} {sid})")
            if request_delay > 0:
                time.sleep(request_delay)
            out_path = model_dir / domain / f"summary_{sid:03d}.json"
            out_path.write_text(json.dumps({
                "survey_id": sid,
                "domain": domain,
                "model": model,
                "summary": summary,
                "ground_truth": survey["ground_truth"],
            }, indent=2, ensure_ascii=False), encoding="utf-8")

        for domain in domains:
            surveys_todo = pending_by_domain.get(domain, [])
            n_cached = 10 - len(surveys_todo)

            if not surveys_todo:
                print(f"  {domain}: 10/10 cached")
                continue

            t0 = time.time()

            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {executor.submit(summarise_survey, domain, s): s for s in surveys_todo}
                for future in as_completed(futures):
                    future.result()  # re-raise any exceptions

            domain_time = time.time() - t0
            all_domain_times.append(domain_time)
            cache_note = f" ({n_cached} cached)" if n_cached else ""
            print(f"  ✓ {domain}: {len(surveys_todo)}/10 done{cache_note}  [{fmt_duration(domain_time)}]")

        model_time = sum(all_domain_times)
        print(f"\n  ✓ {model} complete — {fmt_duration(model_time)} total\n")

    total_elapsed = time.time() - overall_start
    print(f"{'='*60}")
    print(f"✓ All models complete in {fmt_duration(total_elapsed)}")