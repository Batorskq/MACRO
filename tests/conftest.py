"""Put src/ on sys.path so `pytest` can import the project's flat modules.

Mirrors the import shim each runnable script carries, but for the test runner:
pytest imports test modules without running them as __main__, so it needs the
path set up here. See src/_bootstrap.py for what gets added.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import _bootstrap  # noqa: E402,F401  (adds src/<category>/ dirs to sys.path)
