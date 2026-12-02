"""Release gate. Nothing is pushed or merged until this prints PASS on every row.

    python mocktest/run_mocktest.py            # full gate
    python mocktest/run_mocktest.py --fast     # skip the notebook execution step

Each check is a function returning (ok, detail). Checks are independent: one
failure does not hide the others, because knowing *everything* that is broken is
cheaper than finding out one at a time.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
REQUIRED_DOCS = ["01-PLAN", "02-ARCHITECTURE", "03-DEV-PLAN", "04-CHECKLIST",
                 "05-MOCKTEST", "06-DECISIONS", "07-OPERATIONS", "NOTION"]


def _run(args: list[str], timeout: int = 900) -> tuple[int, str]:
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                       timeout=timeout, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def check_imports() -> tuple[bool, str]:
    missing = []
    for mod in ("numpy", "matplotlib", "nbformat", "pytest"):
        rc, _ = _run([PY, "-c", f"import {mod}"], timeout=120)
        if rc:
            missing.append(mod)
    return (not missing, "all present" if not missing else f"missing: {missing}")


def check_unit_tests() -> tuple[bool, str]:
    rc, out = _run([PY, "-m", "pytest", "tests", "-q"])
    tail = [l for l in out.strip().splitlines() if "passed" in l or "failed" in l]
    return rc == 0, tail[-1] if tail else out[-200:]


def check_eval_results() -> tuple[bool, str]:
    p = ROOT / "results" / "summary.json"
    if not p.exists():
        return False, "results/summary.json missing — run `python -m kvtier.cli eval`"
    s = json.loads(p.read_text(encoding="utf-8"))
    problems = []
    if s.get("kv_bytes_per_token") != 147456:
        problems.append("kv bytes/token != 147456")
    if not s.get("knee") or not s.get("slo"):
        problems.append("knee/slo sections empty")
    figs = list((ROOT / "figures").glob("*.png"))
    if len(figs) < 8:
        problems.append(f"only {len(figs)} figures")
    md = ROOT / "results" / "EVAL.md"
    if not md.exists() or "Capacity knee" not in md.read_text(encoding="utf-8"):
        problems.append("EVAL.md missing or incomplete")
    return not problems, "; ".join(problems) or f"summary + {len(figs)} figures OK"


def check_docs() -> tuple[bool, str]:
    missing = [d for d in REQUIRED_DOCS if not (ROOT / "docs" / f"{d}.md").exists()]
    if not (ROOT / "README.md").exists():
        missing.append("README")
    thin = [d for d in REQUIRED_DOCS
            if (ROOT / "docs" / f"{d}.md").exists()
            and len((ROOT / "docs" / f"{d}.md").read_text(encoding="utf-8")) < 800]
    if missing or thin:
        return False, f"missing={missing} thin={thin}"
    return True, f"{len(REQUIRED_DOCS)} docs + README"


def check_notebooks_structure() -> tuple[bool, str]:
    import nbformat
    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if len(nbs) < 7:
        return False, f"expected 7 notebooks, found {len(nbs)}"
    bad = []
    for nb_path in nbs:
        nb = nbformat.read(nb_path, as_version=4)
        tags = [t for c in nb.cells for t in c.metadata.get("tags", [])]
        if "exercise" not in tags or "solution" not in tags or "test" not in tags:
            bad.append(f"{nb_path.name}:{sorted(set(tags))}")
    return not bad, "; ".join(bad) or f"{len(nbs)} notebooks with exercise/test/solution"


def check_notebooks_run() -> tuple[bool, str]:
    """Execute setup+solution cells, then the test cells. The answers must work."""
    import nbformat
    failures = []
    for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(nb_path, as_version=4)
        ns: dict = {"__name__": "__nb__"}
        body, tests = [], []
        for c in nb.cells:
            if c.cell_type != "code":
                continue
            tags = c.metadata.get("tags", [])
            if "setup" in tags or "solution" in tags:
                body.append(c.source)
            elif "test" in tags:
                tests.append(c.source)
        try:
            for src in body + tests:
                exec(compile(src, str(nb_path), "exec"), ns)
        except Exception as exc:
            failures.append(f"{nb_path.name}: {type(exc).__name__}: {exc}"[:160])
    return not failures, "; ".join(failures) or "all notebook answers execute and pass"


def check_demo() -> tuple[bool, str]:
    rc, out = _run([PY, "demo/run_demo.py", "--fast"], timeout=600)
    if rc != 0:
        return False, out.strip()[-250:]
    return ("KV-Tier demo complete" in out), out.strip().splitlines()[-1][:120]


def check_portfolio() -> tuple[bool, str]:
    pdf = ROOT / "report" / "KV-Tier-Portfolio.pdf"
    html = ROOT / "report" / "portfolio.html"
    if not html.exists():
        return False, "report/portfolio.html missing"
    if not pdf.exists():
        return False, "PDF not built — see docs/07-OPERATIONS.md §6"
    kb = pdf.stat().st_size / 1024
    return kb > 20, f"{kb:.0f} KB"


CHECKS = [
    ("dependencies", check_imports),
    ("unit tests", check_unit_tests),
    ("eval results", check_eval_results),
    ("docs", check_docs),
    ("notebook structure", check_notebooks_structure),
    ("notebook answers", check_notebooks_run),
    ("interviewer demo", check_demo),
    ("portfolio pdf", check_portfolio),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip notebook execution")
    args = ap.parse_args()

    rows = []
    for name, fn in CHECKS:
        if args.fast and name == "notebook answers":
            rows.append((name, None, "skipped (--fast)", 0.0))
            continue
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"[:200]
        rows.append((name, ok, detail, time.perf_counter() - t0))

    width = max(len(n) for n, *_ in rows)
    print("\n" + "=" * (width + 58))
    print(f"{'CHECK'.ljust(width)}  RESULT  TIME    DETAIL")
    print("-" * (width + 58))
    for name, ok, detail, secs in rows:
        mark = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{name.ljust(width)}  {mark:<6}  {secs:5.1f}s  {detail[:70]}")
    failed = [n for n, ok, *_ in rows if ok is False]
    print("=" * (width + 58))
    if failed:
        print(f"MOCK TEST FAILED: {failed}\nDo not push or merge until these pass.")
        return 1
    print("MOCK TEST PASSED — safe to push and merge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
