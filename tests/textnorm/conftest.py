"""Make the in-tree package importable when it is not installed (same approach as
tests/test_parity.py)."""

import sys
from pathlib import Path

_PY = Path(__file__).resolve().parents[2] / "python"
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))
