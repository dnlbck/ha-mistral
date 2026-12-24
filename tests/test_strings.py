"""Tests for the integrity of the integration's string/translation files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

INTEGRATION_DIR = (
    Path(__file__).parent.parent / "custom_components" / "mistral_conversation"
)
STRINGS_FILE = INTEGRATION_DIR / "strings.json"
TRANSLATIONS_DIR = INTEGRATION_DIR / "translations"

TRANSLATION_KEY_RE = re.compile("translation_key=[\"']([^\"']+)[\"']")


def _load_json(path: Path) -> Any:
    """Load a JSON file, failing the test if it does not parse."""
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as err:
        pytest.fail(f"{path} is not valid JSON: {err}")


def _leaf_keys(data: Any, prefix: str = "") -> set[str]:
    """Return the dotted paths of the leaf keys of a nested mapping."""
    keys: set[str] = set()
    for key, value in data.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            keys.update(_leaf_keys(value, dotted))
        else:
            keys.add(dotted)
    return keys


def test_translation_files_parse_with_identical_keys() -> None:
    """All translations parse as JSON and match the strings.json key set."""
    reference = _leaf_keys(_load_json(STRINGS_FILE))

    translation_files = sorted(TRANSLATIONS_DIR.glob("*.json"))
    assert translation_files, f"no translation files found in {TRANSLATIONS_DIR}"

    mismatches = []
    for path in translation_files:
        keys = _leaf_keys(_load_json(path))
        if keys == reference:
            continue
        missing = sorted(reference - keys)
        extra = sorted(keys - reference)
        mismatches.append(f"{path.name}\n  missing: {missing}\n  extra: {extra}")

    assert not mismatches, "translation files differ from strings.json:\n" + "\n".join(
        mismatches
    )


def test_code_referenced_translation_keys_exist() -> None:
    """Every translation_key used in the code exists under exceptions."""
    exceptions = _load_json(STRINGS_FILE).get("exceptions", {})

    referenced = set()
    for path in sorted(INTEGRATION_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        referenced.update(TRANSLATION_KEY_RE.findall(source))

    assert referenced, "no translation_key references found in the source"

    missing = sorted(referenced - set(exceptions))
    assert not missing, (
        "translation keys referenced in code but missing from strings.json "
        f"exceptions: {missing}"
    )
