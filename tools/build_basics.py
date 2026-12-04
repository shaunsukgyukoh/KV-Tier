"""Generate the beginner track notebooks b01-b16 (14-day interview prep).

    python tools/build_basics.py

Kept separate from build_notebooks.py so regenerating the beginner track does not
rewrite notebooks 01-07. Fix the builders in tools/nb_basics_*.py, not the .ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nb_basics_a as a  # noqa: E402
import nb_basics_b as b  # noqa: E402
import nb_basics_c as c  # noqa: E402
import nb_basics_d as d  # noqa: E402

BUILDERS = [a.b01, a.b02, a.b03, a.b04, b.b05, b.b06, b.b07, b.b08,
            c.b09, c.b10, c.b11, c.b12, d.b13, d.b14, d.b15, d.b16]


def main() -> int:
    for build in BUILDERS:
        out = build()
        print(f"wrote {out.relative_to(out.parent.parent)}")
    print(f"{len(BUILDERS)} notebooks generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
