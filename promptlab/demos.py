"""Inputs for the demonstration experiments and the loader for their recorded results."""
from __future__ import annotations

import json

from promptlab.config import SAMPLES_DIR

DEMO_FILE = SAMPLES_DIR / "demo_experiments.json"

LIBRARY_NOTE = ("Greenfield College Library (fictional), rules for this year. Students may borrow up to 6 books at a time "
                "for 21 days. A loan can be renewed once. The late fine is 3 rupees per day for each book. Reference "
                "books cannot be borrowed. The library opens at 8 am and closes at 9 pm on weekdays.")

# The answer exists only in LIBRARY_NOTE, so a model without the note cannot know it.
PRIVATE = {
    "task": "How many books can a student borrow from the Greenfield College library, and what is the late fine?",
    "examples": [("How many pages can a student print per day in the Greenfield computer lab?",
                  "Limit: 20 pages per day. Fee: none."),
                 ("How long can a student book a Greenfield study room, and what is the deposit?",
                  "Limit: 2 hours per booking. Fee: 50 rupees deposit.")],
    "context": LIBRARY_NOTE,
    "facts": ["6 / six", "3 rupees / three rupees / ₹3"],
    "points": ["books / book", "fine / fee"],
}

# General knowledge: every technique has a fair chance.
GENERAL = {
    "task": "Explain what a context window is in a large language model and why it matters.",
    "examples": [("Explain what a token is in a large language model and why it matters.",
                  "**Meaning:** a small piece of text, such as a word or part of a word.\n"
                  "**Why it matters:** cost and length limits are counted in tokens."),
                 ("Explain what temperature is in a large language model and why it matters.",
                  "**Meaning:** a setting that controls how random the next-token choice is.\n"
                  "**Why it matters:** low values give steady answers, high values give varied ones.")],
    "context": ("Lecture note: the context window is the maximum number of tokens a model can process at once. It covers "
                "the system instruction, the conversation, any documents and the generated answer. When the limit is "
                "reached, older text must be removed and the model can no longer see it."),
    "facts": ["tokens / token", "maximum / limit / limited"],
    "points": ["tokens / token", "input / prompt / conversation / text", "limit / maximum / limited"],
}

TEMPERATURE_PROMPT = "Write a one-sentence slogan for a small coffee shop near a university."
TEMPERATURES = [0.0, 0.7, 1.5]


def load_demos() -> dict | None:
    """Results recorded by scripts/run_demo_experiments.py, or None if it has not been run."""
    try:
        return json.loads(DEMO_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
