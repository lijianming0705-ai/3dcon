"""Black-box validation of standalone Google Colab 4B distillation notebook (SPEC §1.5, CCR-04)."""

from __future__ import annotations

import ast
import json
import re
import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests import REPO_ROOT, has_module

NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_distill_4b_collaborator.ipynb"
HAS_NBFORMAT = has_module("nbformat")

LOCAL_DRIVE_PATTERN = re.compile(r"(?:[A-Za-z]:[/\\]{1,2}|\\\\[A-Za-z0-9_.-]+)")


def _strip_ipython_magics(source: str) -> str:
    """Replace Colab/IPython line & cell magics (!pip, %cd, %%bash) for Python AST checks."""
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return "pass\n"
    cleaned = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass  # ipython magic stripped")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


class TestColabNotebook(unittest.TestCase):
    """Validate nbformat=4, Python AST validity, and zero D:\\ local path dependencies."""

    def test_notebook_exists_and_nbformat_4(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}")

        raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        self.assertEqual(data.get("nbformat"), 4, "Notebook must use nbformat=4")
        self.assertIn("cells", data)
        self.assertGreaterEqual(len(data["cells"]), 3)

        if HAS_NBFORMAT:
            import nbformat

            nb = nbformat.reads(raw_text, as_version=4)
            nbformat.validate(nb)

    def test_all_code_cells_valid_python_ast(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}")
        data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

        code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreater(len(code_cells), 0, "Notebook must contain code cells")

        for idx, cell in enumerate(code_cells):
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            cleaned = _strip_ipython_magics(src)
            try:
                ast.parse(cleaned, filename=f"colab_cell_{idx}.py")
            except SyntaxError as exc:
                self.fail(f"SyntaxError in Colab notebook code cell {idx}: {exc}")

    def test_zero_windows_drive_paths_in_notebook(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}")
        data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

        for idx, cell in enumerate(data.get("cells", [])):
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            # Explicitly forbid D:\ / D:/ / C:\ Windows host paths in Colab notebook
            for forbidden in ("D:\\", "D:/", "C:\\", "C:/"):
                self.assertNotIn(
                    forbidden.lower(),
                    src.lower(),
                    f"Cell {idx} contains local Windows path reference {forbidden!r}",
                )


if __name__ == "__main__":
    unittest.main()
