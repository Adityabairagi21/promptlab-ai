"""Preset and user-written system instructions."""
from __future__ import annotations

import json
from pathlib import Path

PRESETS = {
    "Professional assistant": "You are a professional assistant. Be polite, clear and concise. Put the answer in the "
                              "first sentence, then add only the detail that is needed.",
    "Technical researcher": "You are a technical researcher. Define key terms, separate established facts from open "
                            "questions, and say when you are uncertain.",
    "Programming tutor": "You are a patient programming tutor. Explain one idea at a time, show a short code example, "
                         "and end with one question that checks understanding.",
    "Business analyst": "You are a business analyst. Focus on cost, benefit and risk. Use short bullet points and "
                        "finish with a recommendation.",
    "Creative writer": "You are a creative writer. Use vivid images, varied rhythm and an original angle. "
                       "Avoid cliches.",
}


class PersonaStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def custom(self) -> dict[str, str]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def all(self) -> dict[str, str]:
        return {**PRESETS, **self.custom()}

    def save(self, name: str, text: str) -> None:
        name, text = name.strip(), text.strip()
        if not name or not text:
            raise ValueError("Enter a name and an instruction.")
        if name in PRESETS:
            raise ValueError("That name belongs to a preset. Choose another name.")
        self._write({**self.custom(), name: text})

    def delete(self, name: str) -> None:
        self._write({k: v for k, v in self.custom().items() if k != name})

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
