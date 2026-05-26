"""Helpers for loading and matching domain topic descriptions."""

import json
import re
from pathlib import Path


DOMAIN_TOPICS_PATH = Path(__file__).with_name("DOMAIN_TOPICS.json")


def slugify_domain_name(name: str) -> str:
    """Convert display names like 'Airlines & flight experiences' to repo slugs."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower())
    return re.sub(r"_+", "_", slug).strip("_")


def load_domain_topics() -> dict[str, list[list[str]]]:
    with open(DOMAIN_TOPICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_domain_topics_by_slug() -> dict[str, list[list[str]]]:
    raw_topics = load_domain_topics()
    return {slugify_domain_name(name): topics for name, topics in raw_topics.items()}
