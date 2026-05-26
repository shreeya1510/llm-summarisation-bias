"""Unified LLM client that routes to OpenRouter."""
from openai import OpenAI

from shared.config import MODELS, OPENROUTER_API_KEY


def call_llm(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> str:
    """Route a chat completion to the appropriate provider."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Add it to shared/config.py MODELS.")

    cfg = MODELS[model_name]
    provider = cfg["provider"]
    model_id = cfg["model_id"]

    if provider == "openrouter":
        return _call_openrouter(model_id, system_prompt, user_prompt, temperature)
    else:
        raise ValueError(f"Unknown provider '{provider}' for model '{model_name}'.")


TIMEOUT_SECONDS = 600

def _call_openrouter(model_id, system_prompt, user_prompt, temperature):
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        timeout=TIMEOUT_SECONDS,
    )
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    if not response.choices:
        raise ValueError(f"Model returned empty choices (possible upstream error)")
    return response.choices[0].message.content
