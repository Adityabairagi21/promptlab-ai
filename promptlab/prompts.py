"""Prompt builders, one per technique. Each returns the exact messages sent to the model."""
from __future__ import annotations

import re
from dataclasses import dataclass

from promptlab.schemas import Example, Message

TECHNIQUES = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "contextual": "Contextual", "structured": "Structured"}
DEFAULT_SYSTEM = "You are a helpful assistant. Answer clearly and briefly."


class PromptError(ValueError):
    """The user's input is incomplete."""


def _need(text: str, what: str) -> str:
    text = (text or "").strip()
    if not text:
        raise PromptError(f"{what} is empty.")
    return text


def _start(system: str) -> list[Message]:
    return [Message(role="system", content=system.strip())] if system and system.strip() else []


def zero_shot(task: str, system: str = DEFAULT_SYSTEM) -> list[Message]:
    return [*_start(system), Message(role="user", content=_need(task, "The task"))]


def few_shot(task: str, examples: list[Example], system: str = DEFAULT_SYSTEM) -> list[Message]:
    """Examples are sent as earlier user/assistant turns, the form chat models are trained on."""
    if not examples:
        raise PromptError("Few-shot prompting needs at least one complete example.")
    msgs = _start(system)
    for e in examples:
        msgs += [Message(role="user", content=e.input.strip()), Message(role="assistant", content=e.output.strip())]
    return [*msgs, Message(role="user", content=_need(task, "The task"))]


@dataclass
class ContextBundle:
    background: str = ""
    requirements: str = ""
    documents: str = ""
    extra: str = ""

    def sections(self) -> list[tuple[str, str]]:
        return [(tag, v.strip()) for tag, v in (("background", self.background), ("documents", self.documents),
                                                ("additional_context", self.extra)) if v.strip()]


def contextual(task: str, ctx: ContextBundle, system: str = DEFAULT_SYSTEM, only_context: bool = True) -> list[Message]:
    task = _need(task, "The task")
    if not ctx.sections():
        raise PromptError("Contextual prompting needs some background, a document or additional context.")
    body = "\n\n".join(f"<{tag}>\n{text}\n</{tag}>" for tag, text in ctx.sections())
    rule = ("Answer using only the context above. If the context does not contain the answer, say that it does not."
            if only_context else
            "Use the context above first. If you add anything from your own knowledge, start that sentence with "
            "'General knowledge:'.")
    req = f"\n\nRequirements:\n{ctx.requirements.strip()}" if ctx.requirements.strip() else ""
    return [*_start(system), Message(role="user", content=f"{body}\n\n{rule}{req}\n\nTask: {task}")]


def structured(task: str, instructions: str, system: str = DEFAULT_SYSTEM) -> list[Message]:
    return [*_start(system), Message(role="user", content=f"{_need(task, 'The task')}\n\n{instructions.strip()}")]


def render(messages: list[Message]) -> str:
    return "\n\n".join(f"[{m.role}]\n{m.content}" for m in messages)


_ACTION = re.compile(r"^\W*(explain|write|list|summari[sz]e|classify|compare|translate|describe|give|create|generate|"
                     r"extract|rewrite|analy[sz]e|convert|find|calculate|identify|name|suggest|define|outline)\b", re.I)
_LIMIT = re.compile(r"\b(\d+|one|two|three|four|five|ten)\s+(words?|sentences?|points?|bullets?|lines?|items?|steps?|"
                    r"paragraphs?|examples?)\b|\b(at most|no more than|briefly)\b", re.I)
_FORMAT = re.compile(r"\b(json|table|markdown|bullets?|bullet points|numbered|csv|headings?|yaml)\b", re.I)
_AUDIENCE = re.compile(r"\bfor (a |an |the |my )?(\w+ ){0,2}(beginners?|students?|child|children|experts?|audience|"
                       r"managers?|developers?|customers?|teachers?)\b|\blike i'?m\b", re.I)


def characteristics(task: str) -> list[dict]:
    """Simple pattern checks on the wording. They describe the prompt; they do not score it."""
    checks = [
        ("Starts with an action or asks a question", bool(_ACTION.search(task) or "?" in task),
         "Say what to do: explain, list, compare..."),
        ("Sets a length or count", bool(_LIMIT.search(task)), "Add a limit such as 'in 3 sentences'."),
        ("Names an output format", bool(_FORMAT.search(task)), "Add a format such as 'as bullet points'."),
        ("Names an audience", bool(_AUDIENCE.search(task)), "Add who it is for, e.g. 'for a beginner'."),
    ]
    return [{"check": c, "found": ok, "tip": "" if ok else tip} for c, ok, tip in checks]
