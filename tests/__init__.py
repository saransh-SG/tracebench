"""Test package.

Puts ``src`` and the repo root on the import path so the suite runs from a
bare clone with nothing installed:

    python -m unittest discover -s tests -t .
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
