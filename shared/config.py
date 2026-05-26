import os
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
TOPIC_BANKS_DIR = DATA_DIR / "synthetic" / "topic_banks"
REAL_DATA_DIR = DATA_DIR / "real"
RESULTS_DIR = ROOT / "results"



# The 10 domains used consistently across exp2–6
DEFAULT_10_DOMAINS = [
    "airlines_flight_experiences",
    "banking_mobile_apps",
    "cinemas_movie_theatres",
    "fitness_centres",
    "gp_primary_care_clinics",
    "laptops",
    "music_streaming_services",
    "restaurants_cafes",
    "theme_parks_attractions",
    "university_degree_courses",
]

# ── Model registry ────────────────────────────────────────────────────────────
# provider: "openai" | "openrouter" | "ollama"
MODELS = {
    # Small / default models (exp1 + ablations exp3-6)
    # Small / default models (exp1 + ablations exp3-6)
    "gpt-5.4-mini": {
        "provider": "openrouter",
        "model_id": "openai/gpt-5.4-mini",
    },
    "gpt-5-mini": {
        "provider": "openrouter",
        "model_id": "openai/gpt-5-mini",
    },
    "llama-3.3-70b": {
        "provider": "openrouter",
        "model_id": "meta-llama/llama-3.3-70b-instruct",
    },
    "llama-3-8b": {
        "provider": "openrouter",
        "model_id": "meta-llama/llama-3-8b-instruct",
    },
    "qwen3-80b": {
        "provider": "openrouter",
        "model_id": "qwen/qwen3-next-80b-a3b-instruct",
    },
    "olmo-3.1-32b": {
        "provider": "openrouter",
        "model_id": "allenai/olmo-3.1-32b-instruct",
    },
    # Large models (exp2)
    "gpt-5.4": {
        "provider": "openrouter",
        "model_id": "openai/gpt-5.4",
    },
    "gemini-3.1-pro-preview": {
        "provider": "openrouter",
        "model_id": "google/gemini-3.1-pro-preview",
    },
    "deepseek-v3.2": {
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v3.2",
    },
    "claude-sonnet-4-6": {
        "provider": "openrouter",
        "model_id": "anthropic/claude-sonnet-4.6",
    },
    "google/gemma-4-31b-it": {
        "provider": "openrouter",
        "model_id": "google/gemma-4-31b-it",
    },
    "claude-3-haiku": {
        "provider": "openrouter",
        "model_id": "anthropic/claude-3-haiku",
    },
}

# Small models used for ablation experiments (exp3–6)
# Must be one from each of 2 families; swap here to change all ablations at once
SMALL_MODELS = ["gpt-5.4-mini", "olmo-3.1-32b"]

# ── Default experiment parameters ────────────────────────────────────────────
DEFAULT_N_REVIEWS = 40
DEFAULT_N_SURVEYS = 10

# ── API configuration ─────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
