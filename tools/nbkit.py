"""Tiny notebook builder. Cells are plain strings here, JSON is generated.

Writing .ipynb JSON by hand is unreadable and un-reviewable; this keeps the
teaching text as text.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(src: str, tags: list[str] | None = None) -> nbf.NotebookNode:
    c = nbf.v4.new_code_cell(src.strip("\n"))
    if tags:
        c.metadata["tags"] = tags
    return c


def setup(src: str) -> nbf.NotebookNode:
    return code(src, ["setup"])


def exercise(src: str) -> nbf.NotebookNode:
    return code(src, ["exercise"])


def test(src: str) -> nbf.NotebookNode:
    return code(src, ["test"])


def solution(src: str) -> nbf.NotebookNode:
    return code(src, ["solution"])


HEADER = """
> **읽는 순서**: 설명 → `연습` 셀을 직접 채우기 → `채점` 셀 실행 → 막히면 맨 아래 `답안`.
> 답안을 먼저 보면 손이 기억하지 못합니다. 15분 막히면 그때 보세요.
"""

FOOTER_TITLE = "## 면접에서 이걸 어떻게 쓰나"


def write(name: str, title: str, cells: list[nbf.NotebookNode]) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
        "title": title,
    }
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    out = NOTEBOOKS / name
    nbf.write(nb, out)
    return out


BOOTSTRAP = """
# 이 셀은 저장소의 kvtier 패키지를 import 할 수 있게 경로를 잡아줍니다.
import sys, pathlib
ROOT = pathlib.Path.cwd()
if not (ROOT / "kvtier").exists():
    ROOT = ROOT.parent            # notebooks/ 안에서 열었을 때
sys.path.insert(0, str(ROOT))
print("repo root:", ROOT)
"""
