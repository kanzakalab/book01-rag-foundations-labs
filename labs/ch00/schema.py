"""A small JSON Schema subset validator for structured model output.

Covers what this book's prompts use: object, string, integer, number, boolean, array,
enum, required, and additionalProperties: false. Production code should use a full
validator; this one shows what the checks are.
"""

from __future__ import annotations

import json

TYPES = {"object": dict, "string": str, "integer": int, "number": (int, float),
         "boolean": bool, "array": list}


def validate(value, schema: dict, path: str = "$") -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    if expected:
        ok = isinstance(value, TYPES[expected])
        if expected in ("integer", "number") and isinstance(value, bool):
            ok = False
        if not ok:
            return [f"{path}: expected {expected}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if expected == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field {key!r}")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append(f"{path}: unexpected field {key!r}")
        for key, sub in props.items():
            if key in value:
                errors.extend(validate(value[key], sub, f"{path}.{key}"))
    if expected == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


def parse_model_output(text: str, schema: dict) -> tuple[dict | None, list[str]]:
    """Parse a model's reply as JSON and validate it. Never raises on bad model output."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [f"not valid JSON: {exc.msg} at position {exc.pos}"]
    errors = validate(value, schema)
    return (value if not errors else None), errors
