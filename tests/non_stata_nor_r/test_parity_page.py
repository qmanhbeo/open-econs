"""docs/parity.md is generated from the reference tests and must match them.

Rebuild it with ``python .github/scripts/build_parity_page.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_parity_page", ROOT / ".github" / "scripts" / "build_parity_page.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def test_every_reference_test_file_is_on_the_page():
    mod = _builder()
    listed = {f for r in mod.ROWS for f in r.stata_files + r.r_files}
    on_disk = {
        str(p.relative_to(ROOT))
        for d in ("tests/stata/tests", "tests/r/tests")
        for p in (ROOT / d).glob("test_*.py")
    }
    missing = sorted(on_disk - listed)
    assert not missing, f"add these reference test files to ROWS: {missing}"
    assert not sorted(listed - on_disk), "ROWS lists files that do not exist"


def test_parity_page_is_up_to_date():
    mod = _builder()
    assert (ROOT / "docs" / "parity.md").read_text() == mod.build(), (
        "docs/parity.md is out of date; run .github/scripts/build_parity_page.py"
    )
