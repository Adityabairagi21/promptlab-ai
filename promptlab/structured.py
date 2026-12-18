"""Structured output: format instructions, parsing and validation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

FORMATS = {"json": "JSON", "markdown": "Markdown", "table": "Table", "template": "Custom template"}
FIELD_TYPES: dict[str, Any] = {"text": str, "number": float, "true/false": bool, "list of text": list[str]}
_PLACEHOLDER = re.compile(r"\{\{\s*\w+\s*\}\}")


class StructuredAnswer(BaseModel):
    """Default JSON schema."""
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    key_points: list[str] = Field(min_length=1)


def build_schema(fields: list[tuple[str, str]]) -> type[BaseModel]:
    """A Pydantic model from (name, type label) pairs chosen in the interface."""
    if not fields:
        raise ValueError("Add at least one field.")
    spec: dict[str, Any] = {}
    for name, kind in fields:
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or hasattr(BaseModel, name):
            raise ValueError(f"'{name}' cannot be a field name. Use letters, digits and underscores.")
        if name in spec:
            raise ValueError(f"The field '{name}' appears twice.")
        spec[name] = (FIELD_TYPES[kind], ...)
    return create_model("CustomAnswer", __config__=ConfigDict(extra="forbid"), **spec)


def _sample(schema: dict) -> Any:
    kind = schema.get("type")
    if kind == "array":
        return ["<text>", "<text>"]
    return {"string": "<text>", "number": 0, "integer": 0, "boolean": True}.get(kind, "<text>")


def instructions(fmt: str, schema: type[BaseModel] = StructuredAnswer, columns: list[str] | None = None,
                 template: str = "") -> str:
    if fmt == "json":
        props = schema.model_json_schema()["properties"]
        shape = json.dumps({k: _sample(v) for k, v in props.items()}, indent=2)
        return ("Reply with one valid JSON object and nothing else. Use exactly these keys and value types, and "
                f"replace the placeholders with your answer:\n{shape}")
    if fmt == "markdown":
        return "Reply in Markdown with a '## ' heading, then a bullet list that uses '- '."
    if fmt == "table":
        if not columns:
            raise ValueError("Add at least one column.")
        return (f"Reply with only a Markdown table with these columns: {', '.join(columns)}.\n"
                f"Start with this header:\n| {' | '.join(columns)} |\n|{'|'.join(' --- ' for _ in columns)}|")
    if fmt == "template":
        if not _PLACEHOLDER.search(template):
            raise ValueError("The template needs at least one placeholder such as {{summary}}.")
        return ("Fill in this template. Keep its fixed text exactly and replace each {{placeholder}}. "
                f"Reply with only the filled template:\n{template.strip()}")
    raise ValueError(f"Unknown format {fmt!r}")


@dataclass
class Validation:
    ok: bool
    data: Any = None
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _extract_object(text: str) -> tuple[Any, bool]:
    """(parsed object, True if it was the whole reply). Raises ValueError when there is none."""
    stripped = text.strip()
    try:
        return json.loads(stripped), True
    except json.JSONDecodeError:
        pass
    decoder, first = json.JSONDecoder(), None
    for m in re.finditer(r"\{", stripped):
        try:
            return decoder.raw_decode(stripped[m.start():])[0], False
        except json.JSONDecodeError as exc:
            first = first or exc
    raise ValueError(f"not valid JSON ({first.msg})" if first else "the reply contains no JSON object")


def validate_json(text: str, schema: type[BaseModel] = StructuredAnswer) -> Validation:
    try:
        obj, clean = _extract_object(text)
    except ValueError as exc:
        return Validation(False, errors=[str(exc)])
    notes = [] if clean else ["Extra text or a code fence around the JSON was ignored."]
    try:
        return Validation(True, schema.model_validate(obj).model_dump(), notes=notes)
    except ValidationError as exc:
        errs = [f"{'.'.join(map(str, e['loc'])) or 'object'}: {e['msg']}" for e in exc.errors()]
        return Validation(False, obj, errs, notes)


def parse_table(text: str) -> pd.DataFrame | None:
    rows = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    if len(rows) < 3 or not re.fullmatch(r"\|[\s:|-]+", rows[1]):
        return None
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    if any(len(r) != len(head) for r in body) or len(set(head)) != len(head):
        return None
    return pd.DataFrame(body, columns=head)


def validate_output(fmt: str, text: str, schema: type[BaseModel] = StructuredAnswer,
                    columns: list[str] | None = None, template: str = "") -> Validation:
    if fmt == "json":
        return validate_json(text, schema)
    if fmt == "markdown":
        errs = []
        if not re.search(r"^#{1,6} \S", text, re.M):
            errs.append("no heading")
        if not re.search(r"^\s*[-*] \S", text, re.M):
            errs.append("no bullet list")
        return Validation(not errs, text, errs)
    if fmt == "table":
        df = parse_table(text)
        if df is None:
            return Validation(False, errors=["no complete Markdown table found"])
        have = [h.lower() for h in df.columns]
        missing = [c for c in columns or [] if c.lower() not in have]
        return Validation(not missing, df, [f"missing column: {c}" for c in missing])
    fixed = [p.strip() for p in _PLACEHOLDER.split(template) if p.strip()]
    errs = [f"fixed text missing: '{p}'" for p in fixed if p not in text]
    if _PLACEHOLDER.search(text):
        errs.append("a placeholder was not filled")
    return Validation(not errs, text, errs)


def repair_request(errors: list[str]) -> str:
    return ("Your reply did not match the required format: " + "; ".join(errors[:5]) +
            ". Send the corrected reply only, with no explanation.")
