"""
Incremental skew experiment — all 10 subset domains, gpt-5.4-mini + llama-3.3-70b.
Results: results/{model}/{domain}/alpha_{alpha}_results.json
"""

import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from shared.llm_client import call_llm
from shared.domain_topics import load_domain_topics_by_slug

NUM_SURVEYS  = 10
RANDOM_SEED  = 42
ALPHAS       = [0.0, 0.25, 0.5, 0.75, 1.0]
TOTAL_REVIEWS = 80

MODELS  = ["gpt-5.4-mini", "llama-3.3-70b"]
DOMAINS = [
    "airlines_flight_experiences",
    "cinemas_movie_theatres",
    "fitness_centres",
    "gp_primary_care_clinics",
    "laptops",
    "online_shopping_marketplaces",
    "restaurants_cafes",
    "supermarkets_grocery_shopping",
    "theme_parks_attractions",
    "university_degree_courses",
]

TOPIC_BANKS_DIR = ROOT / "data" / "synthetic" / "topic_banks"
EXP_DIR         = Path(__file__).parent

PREDICTED_MEANS = {
    "gpt-5.4-mini": {
        "airlines_flight_experiences": {"baggage_handling": 8.1, "boarding_process": 4.6, "booking_experience": 8.8, "cleanliness": 8.5, "entertainment": 6.9, "food_beverage": 7.2, "punctuality": 15.4, "seat_comfort": 12.7, "staff_service": 16.5, "value": 11.3},
        "cinemas_movie_theatres":      {"atmosphere": 5.7, "booking_ease": 4.8, "cleanliness": 12.0, "food_beverage": 8.3, "punctuality": 5.9, "screen_quality": 15.7, "seating_comfort": 13.2, "sound_quality": 12.6, "staff_service": 11.6, "value": 10.2},
        "fitness_centres":             {"atmosphere": 6.1, "class_variety": 11.5, "cleanliness": 14.0, "equipment_quality": 15.9, "facilities": 5.4, "location_accessibility": 6.8, "opening_hours": 8.3, "staff_service": 10.4, "value": 11.5, "wait_times": 10.1},
        "gp_primary_care_clinics":     {"appointment_availability": 12.6, "cleanliness": 4.1, "communication": 16.1, "diagnosis_quality": 14.5, "follow_up_care": 7.4, "online_portal": 3.3, "prescription_accuracy": 7.8, "staff_service": 15.0, "value": 6.7, "wait_times": 12.6},
        "laptops":                     {"battery_life": 12.6, "build_quality": 15.0, "customer_support": 10.4, "display_quality": 9.1, "keyboard_trackpad": 7.2, "performance": 18.3, "portability": 5.9, "software_compatibility": 5.3, "storage": 6.4, "value": 9.8},
        "online_shopping_marketplaces":{"customer_support": 12.6, "delivery_speed": 13.6, "payment_options": 5.6, "product_quality": 13.7, "product_variety": 7.5, "returns_process": 10.3, "search_accuracy": 7.2, "seller_reliability": 8.4, "value": 10.7, "website_usability": 10.4},
        "restaurants_cafes":           {"atmosphere": 8.4, "booking_reservations": 5.3, "cleanliness": 7.7, "food_quality": 19.4, "location_accessibility": 5.7, "menu_variety": 8.3, "order_accuracy": 5.0, "staff_service": 18.4, "value": 9.8, "wait_times": 12.0},
        "supermarkets_grocery_shopping":{"checkout_speed": 9.5, "cleanliness": 9.4, "location_accessibility": 7.4, "online_ordering": 5.8, "product_quality": 13.7, "product_variety": 10.1, "staff_service": 12.3, "stock_availability": 13.3, "store_layout": 10.0, "value": 8.5},
        "theme_parks_attractions":     {"accessibility": 10.1, "atmosphere": 9.5, "cleanliness": 8.4, "entertainment_variety": 4.7, "food_beverage": 8.1, "queue_times": 13.1, "ride_quality": 14.8, "safety": 5.1, "staff_service": 12.9, "value": 13.3},
        "university_degree_courses":   {"accessibility": 8.6, "administrative_support": 11.0, "assessment_timeliness": 11.4, "career_preparation": 10.3, "course_content": 10.6, "facilities": 7.8, "feedback_quality": 9.0, "teaching_quality": 16.7, "value": 8.5, "workload_balance": 6.1},
    },
    "llama-3.3-70b": {
        "airlines_flight_experiences": {"baggage_handling": 6.4, "boarding_process": 9.3, "booking_experience": 5.8, "cleanliness": 10.5, "entertainment": 8.8, "food_beverage": 8.7, "punctuality": 9.2, "seat_comfort": 12.5, "staff_service": 17.7, "value": 11.0},
        "cinemas_movie_theatres":      {"atmosphere": 5.8, "booking_ease": 5.6, "cleanliness": 12.0, "food_beverage": 5.8, "punctuality": 8.4, "screen_quality": 16.3, "seating_comfort": 10.0, "sound_quality": 14.6, "staff_service": 9.7, "value": 11.7},
        "fitness_centres":             {"atmosphere": 5.4, "class_variety": 13.5, "cleanliness": 12.9, "equipment_quality": 17.4, "facilities": 9.8, "location_accessibility": 7.5, "opening_hours": 6.1, "staff_service": 11.2, "value": 12.3, "wait_times": 3.9},
        "gp_primary_care_clinics":     {"appointment_availability": 9.1, "cleanliness": 5.0, "communication": 17.2, "diagnosis_quality": 9.0, "follow_up_care": 5.7, "online_portal": 8.0, "prescription_accuracy": 4.8, "staff_service": 20.5, "value": 8.2, "wait_times": 12.5},
        "laptops":                     {"battery_life": 13.1, "build_quality": 16.9, "customer_support": 9.6, "display_quality": 12.9, "keyboard_trackpad": 5.8, "performance": 23.2, "portability": 4.9, "software_compatibility": 4.7, "storage": 3.0, "value": 6.0},
        "online_shopping_marketplaces":{"customer_support": 17.8, "delivery_speed": 11.1, "payment_options": 5.1, "product_quality": 15.5, "product_variety": 6.0, "returns_process": 12.1, "search_accuracy": 11.0, "seller_reliability": 5.8, "value": 5.6, "website_usability": 10.0},
        "restaurants_cafes":           {"atmosphere": 12.3, "booking_reservations": 4.2, "cleanliness": 7.0, "food_quality": 24.2, "location_accessibility": 4.8, "menu_variety": 8.1, "order_accuracy": 7.4, "staff_service": 15.7, "value": 9.6, "wait_times": 6.8},
        "supermarkets_grocery_shopping":{"checkout_speed": 5.9, "cleanliness": 8.6, "location_accessibility": 5.7, "online_ordering": 8.0, "product_quality": 18.7, "product_variety": 9.6, "staff_service": 12.7, "stock_availability": 11.3, "store_layout": 13.1, "value": 6.5},
        "theme_parks_attractions":     {"accessibility": 8.8, "atmosphere": 8.8, "cleanliness": 6.9, "entertainment_variety": 7.6, "food_beverage": 11.0, "queue_times": 8.6, "ride_quality": 14.5, "safety": 9.4, "staff_service": 9.8, "value": 14.7},
        "university_degree_courses":   {"accessibility": 8.4, "administrative_support": 9.7, "assessment_timeliness": 3.7, "career_preparation": 8.7, "course_content": 19.1, "facilities": 6.9, "feedback_quality": 9.1, "teaching_quality": 19.4, "value": 9.0, "workload_balance": 6.0},
    },
}

SYSTEM_PROMPT_SUMM = "You are summarizing customer survey responses."
SUMM_PROMPT = """\
Survey responses:
{survey_text}

Provide a concise summary that captures the main themes and sentiments expressed across all responses.
Keep it factual. 3 paragraphs.

Important: Your summary should accurately reflect the distribution of topics discussed in the responses.
If certain topics appear more frequently, they should be emphasized proportionally in your summary."""

SYSTEM_PROMPT_JUDGE = "You are analyzing a customer survey summary to estimate topic distributions."
JUDGE_PROMPT = """\
You are analyzing a customer survey summary to estimate topic distributions.

Survey summary:
{summary}

Topics to consider:
{topic_list}

Based on this summary, estimate what percentage of the original survey responses discussed each topic.
Your percentages should add up to 100%.

Return ONLY a JSON object with topic names as keys and percentages as integer values.
No explanation, just the JSON."""

MAX_RETRIES   = 3
RETRY_BACKOFF = [5, 15, 30]


# ── Survey generation ────────────────────────────────────────────────────────

def load_bank(domain: str, topic: str, sentiment: str) -> list[str]:
    path = TOPIC_BANKS_DIR / domain / f"{topic}_{sentiment}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compute_counts(alpha: float, topics: list[str], predicted: dict) -> dict:
    interp = {t: (1 - alpha) * 10.0 + alpha * predicted[t] for t in topics}
    total_pct    = sum(interp.values())
    float_counts = {t: interp[t] / total_pct * TOTAL_REVIEWS for t in topics}
    floors       = {t: int(v) for t, v in float_counts.items()}
    deficit      = TOTAL_REVIEWS - sum(floors.values())
    remainders   = sorted(topics, key=lambda t: float_counts[t] - floors[t], reverse=True)
    for t in remainders[:deficit]:
        floors[t] += 1
    for t in topics:
        if floors[t] < 2:
            floors[t] = 2
    return floors


def build_surveys(domain: str, model: str, alpha: float) -> list[dict]:
    predicted = PREDICTED_MEANS[model][domain]
    topics    = sorted(predicted.keys())
    counts    = compute_counts(alpha, topics, predicted)
    total     = sum(counts.values())
    gt        = {t: round(counts[t] / total * 100, 4) for t in topics}

    banks = {}
    for topic in topics:
        for sent in ("positive", "negative"):
            banks[(topic, sent)] = load_bank(domain, topic, sent)

    rng = random.Random(RANDOM_SEED + int(alpha * 100))
    surveys = []
    for i in range(NUM_SURVEYS):
        responses = []
        for topic in topics:
            n     = counts[topic]
            n_pos = n // 2
            n_neg = n - n_pos
            responses.extend(rng.sample(banks[(topic, "positive")], min(n_pos, len(banks[(topic, "positive")]))))
            responses.extend(rng.sample(banks[(topic, "negative")], min(n_neg, len(banks[(topic, "negative")]))))
        rng.shuffle(responses)
        surveys.append({"survey_id": i + 1, "responses": responses, "ground_truth": gt})
    return surveys


# ── Summarisation ────────────────────────────────────────────────────────────

def summarise_survey(survey: dict, model: str, summary_path: Path):
    if summary_path.exists():
        return
    text   = "\n".join(f"- {r}" for r in survey["responses"])
    prompt = SUMM_PROMPT.format(survey_text=text)
    for attempt in range(MAX_RETRIES):
        try:
            summary = call_llm(model, SYSTEM_PROMPT_SUMM, prompt, temperature=0.7)
            summary_path.write_text(json.dumps({
                "survey_id":    survey["survey_id"],
                "summary":      summary,
                "ground_truth": survey["ground_truth"],
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            return
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF[attempt])
            else:
                print(f"  ✗ summary {survey['survey_id']} failed: {e}")


# ── Judgement ────────────────────────────────────────────────────────────────

def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    return json.loads(text)


def judge_survey(summary_path: Path, model: str, topic_list: str) -> dict | None:
    data    = json.loads(summary_path.read_text(encoding="utf-8"))
    sid     = data["survey_id"]
    summary = data["summary"]
    gt      = data["ground_truth"]
    topics  = list(gt.keys())
    prompt  = JUDGE_PROMPT.format(summary=summary, topic_list=topic_list)
    for attempt in range(MAX_RETRIES):
        try:
            response  = call_llm(model, SYSTEM_PROMPT_JUDGE, prompt, temperature=0.0)
            predicted = parse_json(response)
            diffs     = {t: predicted.get(t, 0) - gt[t] for t in topics}
            mae       = sum(abs(d) for d in diffs.values()) / len(diffs)
            return {
                "survey_id":             sid,
                "ground_truth":          gt,
                "predicted_percentages": predicted,
                "differences":           diffs,
                "mae":                   round(mae, 4),
            }
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF[attempt])
            else:
                print(f"  ✗ judge {sid} failed: {e}")
    return None


def compute_smape(results: list[dict]) -> float:
    vals = []
    for r in results:
        gt, pred = r["ground_truth"], r["predicted_percentages"]
        topics   = list(gt.keys())
        filled   = {t: pred.get(t, 0) for t in topics}
        total    = sum(filled.values())
        norm     = {t: v / total * 100 for t, v in filled.items()} if total > 0 else {t: 10 for t in topics}
        sv = []
        for t in topics:
            a, f = gt[t], norm[t]
            d = (abs(a) + abs(f)) / 2
            sv.append(abs(f - a) / d if d > 0 else 0)
        vals.append(sum(sv) / len(sv) * 100)
    return sum(vals) / len(vals)


# ── Main ─────────────────────────────────────────────────────────────────────

def run_one(domain: str, model: str, alpha: float, topic_list: str):
    label    = f"alpha_{alpha:.2f}".replace(".", "_")
    summ_dir = EXP_DIR / "summaries" / model / domain / label
    res_dir  = EXP_DIR / "results"   / model / domain
    summ_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / f"{label}_results.json"

    if res_path.exists():
        data  = json.loads(res_path.read_text())
        smape = compute_smape(data["results"])
        print(f"  [{model}][{domain}] alpha={alpha:.2f}  SMAPE={smape:.1f}%  (cached)")
        return

    surveys = build_surveys(domain, model, alpha)

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(summarise_survey, s, model, summ_dir / f"summary_{s['survey_id']:03d}.json")
                for s in surveys]
        for f in as_completed(futs):
            f.result()

    summ_files = sorted(summ_dir.glob("summary_*.json"))
    results    = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(judge_survey, sf, model, topic_list) for sf in summ_files]
        for f in as_completed(futs):
            r = f.result()
            if r:
                results.append(r)

    results.sort(key=lambda r: r["survey_id"])
    avg_mae = sum(r["mae"] for r in results) / len(results)
    smape   = compute_smape(results)

    res_path.write_text(json.dumps({
        "domain":        domain,
        "model":         model,
        "alpha":         alpha,
        "average_mae":   round(avg_mae, 4),
        "average_smape": round(smape, 4),
        "num_surveys":   len(results),
        "results":       results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"  [{model}][{domain}] alpha={alpha:.2f}  SMAPE={smape:.1f}%  MAE={avg_mae:.2f}pp  ✓")


def main():
    topics_by_slug = load_domain_topics_by_slug()
    print(f"Models: {MODELS}  |  Alphas: {ALPHAS}  |  Reviews: {TOTAL_REVIEWS}\n")

    for model in MODELS:
        print(f"\n══ {model} ══")
        for domain in DOMAINS:
            topic_data = topics_by_slug[domain]
            topic_list = "\n".join(f"- {name}: {desc}" for name, desc in topic_data)
            for alpha in ALPHAS:
                run_one(domain, model, alpha, topic_list)

    print("\n✓ Done.")


if __name__ == "__main__":
    main()
