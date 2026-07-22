"""Loads test cases (prompts, context, ids) from the YAML files in
testdata/, keeping test data separate from test logic.

Each file is a list of dicts with a required `id` field (used as the
pytest test name via `ids=case_ids(...)`) and other free-form fields
(e.g. `prompt`, or `question`+`context` for the faithfulness cases).
"""

from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

TESTDATA_DIR = Path(__file__).resolve().parent.parent / "testdata"


def load_cases(
    filename: str, *, required_keys: Optional[Iterable[str]] = None
) -> list[dict[str, Any]]:
    """Loads `testdata/<filename>`.

    `required_keys`, if given, is validated here for every case — fails
    fast with a clear message (pointing at the `id` and the missing
    field) instead of a raw `KeyError` deep inside the test body.
    """
    path = TESTDATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Testdata file not found: {path}")

    cases = yaml.safe_load(path.read_text(encoding="utf-8")) or []

    ids = [case.get("id") for case in cases]
    if any(case_id is None for case_id in ids):
        raise ValueError(f"Every case in {filename!r} needs an 'id' field")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {filename!r}: {ids}")

    if required_keys:
        for case in cases:
            if missing := [key for key in required_keys if key not in case]:
                raise ValueError(
                    f"Case {case['id']!r} in {filename!r} is missing "
                    f"required field(s): {missing}"
                )

    return cases


def case_ids(cases: list[dict[str, Any]]) -> list[str]:
    return [case["id"] for case in cases]
