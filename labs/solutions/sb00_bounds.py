"""Chapter 0, exercise 3: minimum and maximum for numbers, on top of the existing validator."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch00.schema import validate  # noqa: E402


def bounds(value, schema: dict, path: str = "$") -> list[str]:
    errors = []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} is below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} is above the maximum {schema['maximum']}")
    if isinstance(value, dict):
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors += bounds(value[key], sub, f"{path}.{key}")
    return errors


def validate_with_bounds(value, schema: dict) -> list[str]:
    errors = validate(value, schema)
    return errors or bounds(value, schema)      # bounds only make sense once the types are right
