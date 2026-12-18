"""Test package.

Puts ``src`` and the repo root on the import path so the suite runs against a
checkout without installing the package:

    python -m unittest discover -s tests -t .

PyYAML and rich still have to be present -- they are runtime dependencies, not
test ones. There is no test framework to install: these are stdlib unittest.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
