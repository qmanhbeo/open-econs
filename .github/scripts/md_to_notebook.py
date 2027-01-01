"""Build docs/tutorials/applied_micro_tour.ipynb from the Markdown source.

    python .github/scripts/md_to_notebook.py docs/tutorials/applied_micro_tour.md

The Markdown file is the source of truth; the notebook (for Colab) is
generated from it, without outputs.  ```python blocks become code cells, a
```bash block with a pip install becomes a ``%pip install`` cell, and the
text between them becomes Markdown cells.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def convert(md_path: Path) -> dict:
    text = md_path.read_text()
    cells: list[dict] = []
    pos = 0
    for m in re.finditer(r"```(python|bash)\n(.*?)```\n?", text, re.S):
        prose = text[pos:m.start()].strip("\n")
        if prose.strip():
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": prose.splitlines(keepends=True)})
        lang, code = m.group(1), m.group(2).rstrip("\n")
        if lang == "bash":
            code = re.sub(r"^python -m pip install", "%pip install", code, flags=re.M)
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": code.splitlines(keepends=True)})
        pos = m.end()
    tail = text[pos:].strip("\n")
    if tail.strip():
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": tail.splitlines(keepends=True)})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = src.with_suffix(".ipynb")
    out.write_text(json.dumps(convert(src), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}")
