"""Every Python block in the tutorials and the README runs (docs cannot rot).

Each file's blocks run in order in one namespace, in a temporary directory,
the way a reader would paste them.  The Colab notebook for the Applied Micro
Tour must match its Markdown source (rebuild it with
``python .github/scripts/md_to_notebook.py docs/tutorials/applied_micro_tour.md``).
"""

from __future__ import annotations

import importlib.util
import json
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = sorted((ROOT / "docs" / "tutorials").glob("*.md")) + [ROOT / "README.md"]
DOCS = [p for p in DOCS if p.name != "README.md" or p.parent == ROOT]
# The synthetic-control tutorial re-fits synth once per donor (placebo
# inference); it runs with the other synth/placebo tests, not by default.
PARAMS = [
    pytest.param(p, marks=pytest.mark.synth_placebo) if p.name == "synth_control.md" else p
    for p in DOCS
]


@pytest.mark.parametrize("path", PARAMS, ids=lambda p: p.name)
def test_code_blocks_run(path, tmp_path, monkeypatch):
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
    if not blocks:
        pytest.skip("no python blocks")
    monkeypatch.chdir(tmp_path)
    ns: dict = {"__name__": "__tutorial__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, block in enumerate(blocks):
            try:
                exec(compile(block, f"{path.name}[block {i}]", "exec"), ns)
            except Exception as exc:  # pragma: no cover - failure path
                pytest.fail(f"{path.name} block {i} failed: {type(exc).__name__}: {exc}\n{block}")


def test_notebook_matches_markdown():
    spec = importlib.util.spec_from_file_location(
        "md_to_notebook", ROOT / ".github" / "scripts" / "md_to_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = ROOT / "docs" / "tutorials" / "applied_micro_tour.md"
    built = mod.convert(src)
    on_disk = json.loads(src.with_suffix(".ipynb").read_text())
    assert [c["source"] for c in on_disk["cells"]] == [c["source"] for c in built["cells"]], (
        "applied_micro_tour.ipynb is out of date; rebuild it from the Markdown."
    )
