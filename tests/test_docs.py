"""Every code example in docs/ must run as written."""
import pathlib
import re

import pytest

DOCS = sorted((pathlib.Path(__file__).resolve().parents[1] / "docs").glob("*.md"))
BLOCKS = [(d.name, i, b) for d in DOCS for i, b in enumerate(re.findall(r"```python\n(.*?)```", d.read_text(), re.S))]


@pytest.mark.parametrize("doc,i,code", BLOCKS, ids=[f"{d}#{i}" for d, i, _ in BLOCKS])
def test_doc_example_runs(doc, i, code):
    exec(compile(code, f"{doc}#{i}", "exec"), {})
