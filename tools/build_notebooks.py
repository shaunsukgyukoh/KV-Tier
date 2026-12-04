"""Generate the seven interview-prep notebooks.

    python tools/build_notebooks.py

The notebooks are generated, not hand-edited: the teaching text lives in
tools/nb_part*.py where it is reviewable as plain text. Regenerating is safe and
idempotent, so fix the builder, not the .ipynb.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nb_part1  # noqa: E402
import nb_part2  # noqa: E402

BUILDERS = [nb_part1.nb01, nb_part1.nb02, nb_part1.nb03, nb_part1.nb04,
            nb_part2.nb05, nb_part2.nb06, nb_part2.nb07]


def main() -> int:
    for build in BUILDERS:
        out = build()
        print(f"wrote {out.relative_to(out.parent.parent)}")
    print(f"{len(BUILDERS)} notebooks generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
